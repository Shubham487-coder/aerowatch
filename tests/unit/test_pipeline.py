"""Unit tests for the served model package, on a small fake fleet."""

from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest

from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import CONDITIONS, SENSORS, HealthyEngineModel
from aerowatch.models.pipeline import OUTPUT, RulPipeline, predict_flights
from aerowatch.models.rul import RulModel


def _fleet(engines: int = 6, flights: int = 12) -> pd.DataFrame:
    """Every engine: healthy for half its flights, then every sensor drifts up as it wears."""
    rng = np.random.default_rng(0)
    rows = []
    for unit in range(1, engines + 1):
        for cycle in range(1, flights + 1):
            moments = pd.DataFrame(rng.normal(size=(20, len(CONDITIONS))), columns=CONDITIONS)
            rul = flights - cycle
            wear = max(0, flights // 2 - rul)
            for i, sensor in enumerate(SENSORS):
                moments[sensor] = 100 + i + 3 * moments["alt"] + wear + rng.normal(0, 0.1, 20)
            moments["file"], moments["unit"], moments["cycle"] = "DS99", unit, cycle
            moments["t"] = np.arange(20) * 10
            moments["flight_class"], moments["health_state"] = 2, int(wear == 0)
            moments["rul"] = rul
            rows.append(moments)
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def taught() -> tuple[HealthyEngineModel, RulModel]:
    fleet = _fleet()
    healthy = HealthyEngineModel().fit(fleet)
    return healthy, RulModel().fit(build_flight_table(fleet, healthy, with_label=False))


def test_one_row_per_flight_without_answers(taught: tuple[HealthyEngineModel, RulModel]) -> None:
    flying = _fleet(engines=1).drop(columns=["health_state", "rul"])
    result = predict_flights(flying, *taught)
    assert list(result.columns) == OUTPUT
    assert len(result) == 12
    assert (result["low"] <= result["high"]).all()


def test_registry_package_gives_the_same_predictions(
    taught: tuple[HealthyEngineModel, RulModel], tmp_path: Path
) -> None:
    healthy, rul = taught
    files = {"healthy": tmp_path / "healthy.joblib", "rul": tmp_path / "rul.joblib"}
    healthy.save(files["healthy"])
    rul.save(files["rul"])
    mlflow.pyfunc.save_model(
        tmp_path / "package",
        python_model=RulPipeline(),
        artifacts={name: str(path) for name, path in files.items()},
    )
    flying = _fleet(engines=1).drop(columns=["health_state", "rul"])
    served = mlflow.pyfunc.load_model(str(tmp_path / "package")).predict(flying)
    pd.testing.assert_frame_equal(served, predict_flights(flying, healthy, rul))
