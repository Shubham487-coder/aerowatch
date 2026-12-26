"""Teach the final model version (v7: all 60 training engines) and register it as the champion.

Uses the project code only (build_flight_table, HealthyEngineModel, RulModel), the same way the
week-by-week replay of experiment 35 did. The package (models/registry.py) holds both taught
pieces and the project code, so it predicts from flight moments alone. Its judge results
(experiment 35) are logged with it. Before registering, the package is loaded back and must
predict exactly like the model itself.
Registry: model "aerowatch-rul", alias "champion" (aliases, not stages).
"""

import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import HealthyEngineModel
from aerowatch.models.registry import register_package
from aerowatch.models.rul import SETTINGS, RulModel

MOMENTS_FILE = Path("data/processed/moments.parquet")
SCHEDULE_FILE = Path("data/schedule.csv")
RESULTS_FILE = Path("docs/data/project_code_check.csv")
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "aerowatch-rul"
ALIAS = "champion"
VERSION = "v7"


def judge_metrics() -> dict[str, float]:
    """Experiment 35's week-by-week judge results, worn flights and all flights."""
    results = pd.read_csv(RESULTS_FILE)
    judges = results[results["split"] == "test"]
    metrics = {}
    for label, frame in (("worn", judges[judges["health_state"] == 0]), ("all", judges)):
        miss = frame["middle"] - frame["rul"]
        inside = (frame["rul"] >= frame["low"]) & (frame["rul"] <= frame["high"])
        metrics |= {
            f"judges_{label}_rmse": float(np.sqrt(np.mean(miss**2))),
            f"judges_{label}_typical_miss": float(np.median(np.abs(miss))),
            f"judges_{label}_coverage": float(inside.mean()),
            f"judges_{label}_width": float((frame["high"] - frame["low"]).mean()),
            f"judges_{label}_bias": float(miss.mean()),
        }
    return metrics


def main() -> None:
    moments = pd.read_parquet(MOMENTS_FILE)
    schedule = pd.read_csv(SCHEDULE_FILE)
    known = set(schedule.loc[schedule["split"] == "dev", "engine"])
    print(f"teaching {VERSION} on {len(known)} training engines")

    seconds = moments[moments["engine"].isin(known)]
    healthy = HealthyEngineModel().fit(seconds)
    table = build_flight_table(seconds, healthy, with_label=False)
    rul = RulModel().fit(table)
    print(f"margins per stage: {np.round(rul.stage_margins, 1).tolist()}")

    engine = schedule.loc[schedule["split"] == "test", "engine"].iloc[0]
    check_on = moments[moments["engine"] == engine].drop(columns=["health_state", "rul"])

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("rul-registry")
    with mlflow.start_run(run_name=f"{VERSION}: final model, all training engines"):
        mlflow.log_params(
            {
                **SETTINGS,
                "model_version": VERSION,
                "known_engines": len(known),
                "min_stage_flights": rul.min_stage_flights,
                "features": len(rul.features),
            }
        )
        mlflow.log_metrics(judge_metrics())
        mlflow.set_tag("evaluation", "experiment 35")  # MLflow adds the git commit itself
        mlflow.log_artifact(str(RESULTS_FILE))
        version = register_package(healthy, rul, MODEL_NAME, check_on)
    print(f"package check passed on the flights of {engine}")

    MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, version)
    print(f"registered {MODEL_NAME} version {version} as '{ALIAS}'")
    print(f"load it with: mlflow.pyfunc.load_model('models:/{MODEL_NAME}@{ALIAS}')")


if __name__ == "__main__":
    main()
