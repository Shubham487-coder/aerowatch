"""The registry helper, against a throwaway local MLflow (a SQLite file in a temporary folder)."""

from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd

from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import CONDITIONS, SENSORS, HealthyEngineModel
from aerowatch.models.pipeline import predict_flights
from aerowatch.models.registry import register_package
from aerowatch.models.rul import RulModel


def _fleet(engines: int = 6, flights: int = 12) -> pd.DataFrame:
    """Every engine: healthy for half its flights, then every sensor drifts up as it wears."""
    rng = np.random.default_rng(0)
    rows = []
    for unit in range(1, engines + 1):
        for cycle in range(1, flights + 1):
            moments = pd.DataFrame(rng.normal(size=(20, len(CONDITIONS))), columns=CONDITIONS)
            wear = max(0, cycle - flights // 2)
            for i, sensor in enumerate(SENSORS):
                moments[sensor] = 100 + i + 3 * moments["alt"] + wear + rng.normal(0, 0.1, 20)
            moments["file"], moments["unit"], moments["cycle"] = "DS99", unit, cycle
            moments["t"] = np.arange(20) * 10
            moments["flight_class"], moments["health_state"] = 2, int(wear == 0)
            moments["rul"] = flights - cycle
            rows.append(moments)
    return pd.concat(rows, ignore_index=True)


def test_registered_package_predicts_like_the_model(tmp_path: Path) -> None:
    fleet = _fleet()
    healthy = HealthyEngineModel().fit(fleet)
    rul = RulModel().fit(build_flight_table(fleet, healthy, with_label=False))
    flying = _fleet(engines=1).drop(columns=["health_state", "rul"])

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = mlflow.create_experiment("test", artifact_location=(tmp_path / "art").as_uri())
    with mlflow.start_run(experiment_id=experiment):
        first = register_package(healthy, rul, "test-model", flying)
    with mlflow.start_run(experiment_id=experiment):
        second = register_package(healthy, rul, "test-model", flying)
    assert (first, second) == ("1", "2")

    served = mlflow.pyfunc.load_model("models:/test-model/2").predict(flying)
    pd.testing.assert_frame_equal(served, predict_flights(flying, healthy, rul))
