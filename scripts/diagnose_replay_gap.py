"""Find where the API replay and experiment 35 part ways, link by link (about 5-10 minutes).

Takes the worst-differing flight of up to 3 model versions and checks, for that version:
  A. residuals: the engine computed alone vs. within the whole fleet, bit for bit
  B. features: the engine's history so far vs. its rows in the whole-fleet table, bit for bit
  C. training: the version taught from the whole-fleet table (experiment 35's way) vs. from the
     known engines' own table (register_versions.py's way): same table? same predictions?
  D. serving: the registered package vs. the model taught here, on the same history
Needs MLflow running (for D), docs/data/project_code_check.csv and api_realtime_replay.csv.
Run: uv run python scripts/diagnose_replay_gap.py
"""

import json
import os
from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd

from aerowatch.data.versions import versions_from
from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import SENSORS, HealthyEngineModel
from aerowatch.models.rul import NOT_INPUTS, RulModel

KEYS = ["file", "unit", "cycle"]
VALUES = ["low", "middle", "high"]


def differing(a: pd.DataFrame, b: pd.DataFrame, columns: list[str]) -> list[str]:
    """Columns that are not identical bit for bit (empty values count as equal)."""
    return [
        c
        for c in columns
        if not np.array_equal(
            a[c].to_numpy(dtype="float64"), b[c].to_numpy(dtype="float64"), equal_nan=True
        )
    ]


def verdict(bad: list[str]) -> str:
    return "identical" if not bad else f"DIFFER in {len(bad)} columns, e.g. {bad[:5]}"


def worst_flights() -> pd.DataFrame:
    api = pd.read_csv("docs/data/api_realtime_replay.csv")
    ref = pd.read_csv("docs/data/project_code_check.csv")
    both = api.merge(ref, on=["engine", "cycle"], suffixes=("", "_ref"))
    gaps = [(both[c] - both[f"{c}_ref"].clip(lower=0)).abs() for c in VALUES]
    both["gap"] = np.maximum.reduce(gaps)
    worst = both.sort_values("gap", ascending=False).drop_duplicates("version")
    return worst[worst["gap"] > 0.051].head(3)


def main() -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    blas = np.__config__.CONFIG["Build Dependencies"]["blas"]  # type: ignore[attr-defined]
    print(f"numpy {np.__version__}, matrix library: {blas.get('name')} {blas.get('version', '')}")

    moments = pd.read_parquet("data/processed/moments.parquet")
    schedule = pd.read_csv("data/schedule.csv")
    known = versions_from(schedule)
    saved = json.loads(Path("docs/data/replay_versions.json").read_text())
    numbers = {int(v[1:]): info["registry_version"] for v, info in saved.items()}

    for row in worst_flights().itertuples():
        version, engine, cycle = int(row.version), str(row.engine), int(row.cycle)
        title = f"v{version}, {engine} flight {cycle}: API middle {row.middle}"
        print(f"\n=== {title}, experiment {row.middle_ref:.3f}; largest gap {row.gap:.2f} ===")
        learn_seconds = moments[moments["engine"].isin(known[version])]
        healthy = HealthyEngineModel().fit(learn_seconds)
        history = moments[(moments["engine"] == engine) & (moments["cycle"] <= cycle)]
        history = history.assign(health_state=np.nan, rul=np.nan)  # unknown in real use

        # A. residuals
        alone = healthy.residuals(history)[SENSORS].reset_index(drop=True)
        fleet = healthy.residuals(moments)
        in_fleet = fleet[(fleet["engine"] == engine) & (fleet["cycle"] <= cycle)]
        bad = differing(alone, in_fleet[SENSORS].reset_index(drop=True), SENSORS)
        print(f"A. residuals, alone vs in the fleet: {verdict(bad)}")

        # B. features
        fleet_table = build_flight_table(moments, healthy, with_label=False)
        alone_table = build_flight_table(history, healthy, with_label=False)
        features = [c for c in alone_table.columns if c not in NOT_INPUTS]
        rows = alone_table[KEYS].merge(fleet_table, on=KEYS, how="left")
        bad = differing(alone_table, rows, features)
        print(f"B. features, history alone vs whole fleet: {verdict(bad)}")

        # C. training two ways
        engine_of = schedule[[*KEYS, "engine"]]
        learn_fleet = fleet_table.merge(engine_of, on=KEYS)
        learn_fleet = learn_fleet[learn_fleet["engine"].isin(known[version])]
        learn_own = build_flight_table(learn_seconds, healthy, with_label=False)
        same_table = differing(
            learn_own.reset_index(drop=True), learn_fleet.reset_index(drop=True), features
        )
        taught_fleet = RulModel().fit(learn_fleet)
        taught_own = RulModel().fit(learn_own)
        a, b = taught_fleet.predict(alone_table), taught_own.predict(alone_table)
        alike = np.array_equal(a[VALUES].to_numpy(), b[VALUES].to_numpy())
        how = "identically" if alike else "DIFFERENTLY"
        print(f"C. learning tables: {verdict(same_table)}; the two taught models predict {how}")

        # D. serving
        package = mlflow.pyfunc.load_model(f"models:/aerowatch-rul-replay/{numbers[version]}")
        served = package.predict(history.drop(columns=["health_state", "rul"]))
        served = served.reset_index(drop=True)
        alike = np.array_equal(served[VALUES].to_numpy(), b[VALUES].to_numpy())
        last = [served["middle"].iloc[-1], b["middle"].iloc[-1], a["middle"].iloc[-1]]
        print(f"D. registered package vs model taught here: {'identical' if alike else 'DIFFER'}")
        print(
            f"   middle for flight {cycle}: package {last[0]:.3f}, taught here {last[1]:.3f}, "
            f"taught from the fleet table {last[2]:.3f}"
        )


if __name__ == "__main__":
    main()
