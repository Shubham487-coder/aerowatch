"""Unit tests for the RUL model, on a small fake fleet whose wear signal tracks the RUL."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aerowatch.models.rul import EARLY_WEAR, RulModel


def _fleet(engines: int = 10, flights: int = 80, seed: int = 0) -> pd.DataFrame:
    """Each engine flies `flights` flights; `wear` rises as the RUL falls, with some noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, engines + 1):
        rul = np.arange(flights - 1, -1, -1)
        rows.append(
            pd.DataFrame(
                {
                    "file": "DS99",
                    "unit": unit,
                    "cycle": np.arange(1, flights + 1),
                    "wear": 100.0 - rul + rng.normal(0, 2, flights),
                    "noise": rng.normal(size=flights),
                    "health_state": (rul > 40).astype(int),
                    "rul": rul,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def model() -> RulModel:
    return RulModel().fit(_fleet())


def test_inputs_leave_out_identity_and_answers(model: RulModel) -> None:
    assert model.features == ["cycle", "wear", "noise"]


def test_predictions_are_ordered_and_close(model: RulModel) -> None:
    new = _fleet(engines=3, seed=1)
    result = model.predict(new)
    assert list(result.columns) == ["low", "middle", "high", "early_wear"]
    assert result.index.equals(new.index)
    assert (result["low"] <= result["middle"]).all()
    assert (result["middle"] <= result["high"]).all()
    assert np.sqrt(np.mean((result["middle"] - new["rul"]) ** 2)) < 6


def test_range_is_right_about_8_times_in_10(model: RulModel) -> None:
    new = _fleet(engines=5, seed=2)
    result = model.predict(new)
    inside = (new["rul"] >= result["low"]) & (new["rul"] <= result["high"])
    assert 0.7 <= inside.mean() <= 0.95


def test_early_wear_when_middle_is_above_60(model: RulModel) -> None:
    result = model.predict(_fleet(engines=2, seed=3))
    assert result["early_wear"].equals(result["middle"] > EARLY_WEAR)
    assert result["early_wear"].any() and not result["early_wear"].all()


def test_stage_with_few_flights_uses_the_overall_margin() -> None:
    strict = RulModel(min_stage_flights=10**6).fit(_fleet())
    assert np.allclose(strict.stage_margins, strict.overall_margin)


def test_save_and_load_give_the_same_predictions(model: RulModel, tmp_path: Path) -> None:
    path = tmp_path / "v1" / "rul.joblib"
    model.save(path)
    new = _fleet(engines=2, seed=4)
    pd.testing.assert_frame_equal(model.predict(new), RulModel.load(path).predict(new))


def test_refuses_too_few_engines_and_missing_inputs(model: RulModel) -> None:
    with pytest.raises(ValueError, match="at least 5 engines"):
        RulModel().fit(_fleet(engines=4))
    with pytest.raises(ValueError, match="missing columns"):
        model.predict(_fleet(engines=1).drop(columns=["wear"]))
    with pytest.raises(RuntimeError, match="fit the model"):
        RulModel().predict(_fleet(engines=1))
