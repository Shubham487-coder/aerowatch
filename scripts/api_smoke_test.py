"""Check the running API on real data: its answers must equal the registered model's own.

Start MLflow (make up) and the API first:
    uv run uvicorn aerowatch.api.main:build_app --factory --port 8800
then: uv run python scripts/api_smoke_test.py
Sends the first 40 flights of 2 test engines (real moments, every 10th second), asks the model
in the registry directly for the same flights, and compares. Also checks that bad data is refused.
"""

import os
import time

import httpx
import mlflow.pyfunc
import pandas as pd

from aerowatch.features.condition_norm import CONDITIONS, SENSORS

API = os.environ.get("AEROWATCH_API", "http://127.0.0.1:8800/api/v1")
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MOMENTS_FILE = "data/processed/moments.parquet"
FLIGHTS = 40
COLUMNS = ["file", "unit", "cycle", "flight_class", "t", *CONDITIONS, *SENSORS]


def as_request(moments: pd.DataFrame) -> dict:
    engines = []
    for (file, unit), engine in moments.groupby(["file", "unit"]):
        flights = []
        for cycle, flight in engine.groupby("cycle"):
            readings = {c: flight[c].astype(float).tolist() for c in ["t", *CONDITIONS, *SENSORS]}
            flights.append(
                {"cycle": int(cycle), "flight_class": int(flight["flight_class"].iloc[0])}
                | readings
            )
        engines.append({"file": str(file), "unit": int(unit), "flights": flights})
    return {"engines": engines}


def main() -> None:
    health = httpx.get(f"{API}/health", timeout=10).json()["data"]
    name, alias, version = health["model_name"], health["model_alias"], health["model_version"]
    print(f"API is up: {name}@{alias} version {version}")

    moments = pd.read_parquet(MOMENTS_FILE, columns=[*COLUMNS, "split"])
    judges = moments[moments["split"] == "test"]
    chosen = judges[["file", "unit"]].drop_duplicates().iloc[[0, 20]]
    sample = judges.merge(chosen, on=["file", "unit"])
    sample = sample[sample["cycle"] <= FLIGHTS][COLUMNS]
    request = as_request(sample)

    start = time.perf_counter()
    response = httpx.post(f"{API}/predict", json=request, timeout=120)
    seconds = time.perf_counter() - start
    response.raise_for_status()
    answers = response.json()["data"]
    print(f"/predict answered {len(answers)} engines in {seconds:.1f} s")

    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
    direct = model.predict(sample).sort_values("cycle").groupby(["file", "unit"]).tail(1)
    direct = direct.set_index(["file", "unit"])

    all_match = True
    for a in answers:
        expected = max(0.0, round(float(direct.loc[(a["file"], a["unit"]), "middle"]), 1))
        match = abs(a["rul_middle"] - expected) < 1e-6
        all_match &= match
        print(
            f"  {a['file']} unit {a['unit']} after flight {a['cycle']}: {a['message']} "
            f"(range {a['rul_low']}-{a['rul_high']}, {a['status']}) | direct {expected} "
            f"{'MATCH' if match else 'MISMATCH'}"
        )

    bad = request["engines"][0] | {"flights": request["engines"][0]["flights"][:1]}
    bad["flights"] = [bad["flights"][0] | {"T50": [-5.0] * len(bad["flights"][0]["t"])}]
    refused = httpx.post(f"{API}/predict", json={"engines": [bad]}, timeout=30)
    error = refused.json()["error"]
    print(f"negative exhaust temperature -> {refused.status_code} (expect 422): {error}")

    ok = all_match and refused.status_code == 422
    print("\nall checks passed" if ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
