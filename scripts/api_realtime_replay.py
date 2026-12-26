"""The real-time test of the API: all 99 engines, week by week, through the running API.

Exactly as in use: every week, each engine that flies sends its whole history so far and gets
answers for that week's flights; at each promotion week the alias champion moves to the next
version (v1 ... v7) and the API reloads it through POST /admin/reload, without a restart. Every
answer is compared with experiment 35, the same replay run directly on the project code
(make evaluate; same flight, same version): 6,905 flights. The headline
numbers are then computed again from the API's answers alone.

Before: make up; uv run python scripts/register_versions.py; then start the API on the replay
model with an admin token (PowerShell):
    $env:AEROWATCH_MODEL_NAME = "aerowatch-rul-replay"
    $env:AEROWATCH_ADMIN_TOKEN = "<any long random text>"
    uv run uvicorn aerowatch.api.main:build_app --factory --port 8800
and in a second terminal, with the same AEROWATCH_ADMIN_TOKEN set:
    uv run python scripts/api_realtime_replay.py
Takes about 30-45 minutes (about 1,000 requests, each with an engine's whole history).
"""

import json
import os
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from aerowatch.data.versions import version_at, versions_from
from aerowatch.features.condition_norm import CONDITIONS, SENSORS

API = os.environ.get("AEROWATCH_API", "http://127.0.0.1:8800/api/v1")
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "aerowatch-rul-replay"
MOMENTS_FILE = Path("data/processed/moments.parquet")
SCHEDULE_FILE = Path("data/schedule.csv")
VERSIONS_FILE = Path("docs/data/replay_versions.json")
REFERENCE = Path("docs/data/project_code_check.csv")  # experiment 35: make evaluate
OUT_FILE = Path("docs/data/api_realtime_replay.csv")
READINGS = ["t", *CONDITIONS, *SENSORS]
TOLERANCE = 0.051  # the API answers with 1 decimal, so it may differ by up to 0.05


class FlightCache:
    """Each flight in request form, built once (an engine's history is re-sent every week)."""

    def __init__(self, moments: pd.DataFrame) -> None:
        self._by_engine = dict(list(moments.groupby("engine")))
        self._built: dict[tuple[str, int], dict] = {}

    def history(self, engine: str, up_to: int) -> dict:
        moments = self._by_engine[engine]
        flights = []
        for cycle in range(1, up_to + 1):
            if (engine, cycle) not in self._built:
                flight = moments[moments["cycle"] == cycle]
                readings = {c: flight[c].astype(float).tolist() for c in READINGS}
                self._built[(engine, cycle)] = {
                    "cycle": cycle,
                    "flight_class": int(flight["flight_class"].iloc[0]),
                } | readings
            flights.append(self._built[(engine, cycle)])
        first = moments.iloc[0]
        return {"file": str(first["file"]), "unit": int(first["unit"]), "flights": flights}


def scores(frame: pd.DataFrame) -> dict[str, float]:
    miss = frame["middle"] - frame["rul"]
    inside = (frame["rul"] >= frame["low"]) & (frame["rul"] <= frame["high"])
    return {
        "rmse": float(np.sqrt(np.mean(miss**2))),
        "typical_miss": float(np.median(np.abs(miss))),
        "coverage": float(inside.mean()),
        "width": float((frame["high"] - frame["low"]).mean()),
        "bias": float(miss.mean()),
    }


def promote(client: httpx.Client, registry: MlflowClient, number: str, token: str) -> None:
    registry.set_registered_model_alias(MODEL_NAME, "champion", number)
    reloaded = client.post("/admin/reload", headers={"X-Admin-Token": token})
    reloaded.raise_for_status()
    serving = client.get("/health").json()["data"]["model_version"]
    if serving != number:
        raise RuntimeError(f"API serves version {serving}, expected {number}")


def main() -> None:
    token = os.environ["AEROWATCH_ADMIN_TOKEN"]
    saved = json.loads(VERSIONS_FILE.read_text())
    numbers = {int(v[1:]): info["registry_version"] for v, info in saved.items()}
    version_of_number = {n: v for v, n in numbers.items()}
    schedule = pd.read_csv(SCHEDULE_FILE)
    known = versions_from(schedule)
    columns = ["engine", "file", "unit", "cycle", "flight_class", *READINGS]
    cache = FlightCache(pd.read_parquet(MOMENTS_FILE, columns=columns))
    registry = MlflowClient(tracking_uri=TRACKING_URI)

    rows, live, start = [], None, time.perf_counter()
    with httpx.Client(base_url=API, timeout=600) as client:
        if client.get("/health").json()["data"]["model_name"] != MODEL_NAME:
            raise RuntimeError(f"start the API with AEROWATCH_MODEL_NAME={MODEL_NAME}")
        for week, flown in schedule.groupby("week"):
            version = version_at(int(week))
            if version != live:
                promote(client, registry, numbers[version], token)
                live = version
                print(
                    f"week {week}: v{version} promoted and reloaded ({len(known[version])} engines)"
                )
            active = flown[~flown["engine"].isin(known[version])]
            for engine, its_flights in active.groupby("engine"):
                cycles = set(its_flights["cycle"])
                body = {"engines": [cache.history(engine, max(cycles))]}
                response = client.post("/predict", params={"answer": "all"}, json=body)
                response.raise_for_status()
                for a in response.json()["data"]:
                    if a["cycle"] in cycles:
                        rows.append(
                            {
                                "engine": engine,
                                "cycle": a["cycle"],
                                "week": int(week),
                                "low": a["rul_low"],
                                "middle": a["rul_middle"],
                                "high": a["rul_high"],
                                "status": a["status"],
                                "version": version_of_number[a["model_version"]],
                            }
                        )
            if int(week) % 10 == 0:
                minutes = (time.perf_counter() - start) / 60
                print(f"  week {week}: {len(rows)} flights answered, {minutes:.1f} min")

    api = pd.DataFrame(rows)
    expected = pd.read_csv(REFERENCE)
    both = api.merge(
        expected, on=["engine", "cycle"], how="outer", suffixes=("", "_ref"), indicator=True
    )
    minutes = (time.perf_counter() - start) / 60
    in_both = int((both["_merge"] == "both").sum())
    print(f"\n{len(api)} flights answered in {minutes:.1f} min; experiment 35 has {len(expected)}")
    print(f"flights in both: {in_both}")
    both = both[both["_merge"] == "both"].copy()
    gaps = {
        c: (both[c] - both[f"{c}_ref"].clip(lower=0)).abs().max() for c in ("low", "middle", "high")
    }
    same_version = bool((both["version"] == both["version_ref"]).all())
    same_early_wear = bool(((both["status"] == "EARLY_WEAR") == both["early_wear"]).all())
    rounded = {c: round(float(g), 3) for c, g in gaps.items()}
    print(f"largest gaps (flights): {rounded}")
    print(f"same version for every flight: {same_version}; early wear agrees: {same_early_wear}")

    judges = both[both["split"] == "test"]
    worn = judges[judges["health_state"] == 0]
    from_api = scores(worn)
    reference = scores(
        worn.assign(low=worn["low_ref"], middle=worn["middle_ref"], high=worn["high_ref"])
    )
    print("\njudges, worn flights: from the API's answers (experiment 35 directly)")
    for name, value in from_api.items():
        print(f"  {name}: {value:.2f}  ({reference[name]:.2f})")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    api.to_csv(OUT_FILE, index=False)
    ok = (
        len(api) == len(expected) == len(both)
        and max(gaps.values()) <= TOLERANCE
        and same_version
        and same_early_wear
    )
    print("\nall checks passed" if ok else f"\nSOME CHECKS FAILED: see {OUT_FILE}")


if __name__ == "__main__":
    main()
