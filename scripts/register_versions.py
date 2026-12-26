"""Teach every model version v1-v7 as in the week-by-week replay and register each one.

For the real-time test of the API (scripts/api_realtime_replay.py). Registered under a separate
name, aerowatch-rul-replay, so the real aerowatch-rul@champion is never touched. Version vk learns
from the training engines known at its promotion week (experiment 35, project code only). Each
registry version gets the tag model_version = v1 ... v7. Takes about 10 minutes.
"""

import json
import os
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from aerowatch.data.versions import PROMOTION_WEEK, versions_from
from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import HealthyEngineModel
from aerowatch.models.registry import register_package
from aerowatch.models.rul import RulModel

MOMENTS_FILE = Path("data/processed/moments.parquet")
SCHEDULE_FILE = Path("data/schedule.csv")
VERSIONS_FILE = Path("docs/data/replay_versions.json")
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "aerowatch-rul-replay"


def main() -> None:
    moments = pd.read_parquet(MOMENTS_FILE)
    schedule = pd.read_csv(SCHEDULE_FILE)
    judge = schedule.loc[schedule["split"] == "test", "engine"].iloc[0]
    check_on = moments[moments["engine"] == judge].drop(columns=["health_state", "rul"])

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("rul-replay-versions")
    registry = {}
    for version, known in versions_from(schedule).items():
        seconds = moments[moments["engine"].isin(known)]
        healthy = HealthyEngineModel().fit(seconds)
        rul = RulModel().fit(build_flight_table(seconds, healthy, with_label=False))
        with mlflow.start_run(run_name=f"replay v{version}: {len(known)} training engines"):
            mlflow.log_params({"model_version": f"v{version}", "known_engines": len(known)})
            number = register_package(healthy, rul, MODEL_NAME, check_on)
        MlflowClient().set_model_version_tag(MODEL_NAME, number, "model_version", f"v{version}")
        registry[f"v{version}"] = {
            "registry_version": number,
            "promotion_week": PROMOTION_WEEK[version],
        }
        print(f"v{version}: {len(known)} engines -> {MODEL_NAME} version {number}")

    VERSIONS_FILE.write_text(json.dumps(registry, indent=2))
    first = registry["v1"]["registry_version"]
    MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", first)
    print(f"\n{MODEL_NAME}@champion -> version {first} (v1); versions saved to {VERSIONS_FILE}")


if __name__ == "__main__":
    main()
