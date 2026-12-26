"""Unit tests for the healthy-engine model, on small fake tables built inside the tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aerowatch.features.condition_norm import CONDITIONS, SENSORS, HealthyEngineModel


def _table(seed: int = 0, health_state: int = 1, fault: float = 0.0) -> pd.DataFrame:
    """500 fake moments where every sensor follows one fixed curved rule of the conditions."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(rng.normal(size=(500, len(CONDITIONS))), columns=CONDITIONS)
    alt, mach, tra, t2 = (table[c] for c in CONDITIONS)
    for i, sensor in enumerate(SENSORS):
        table[sensor] = 100 + i + 5 * alt - 2 * mach + 3 * tra**2 + alt * t2 + fault
    table["unit"] = 1
    table["cycle"] = np.arange(500) // 50 + 1
    table["health_state"] = health_state
    return table


def test_new_healthy_moments_give_residuals_near_zero() -> None:
    model = HealthyEngineModel().fit(_table(seed=0))
    residuals = model.residuals(_table(seed=1))  # moments the model never saw
    assert residuals[SENSORS].abs().to_numpy().max() < 0.1


def test_learns_only_from_healthy_rows_and_shows_a_fault() -> None:
    healthy = _table(seed=0)
    worn = _table(seed=1, health_state=0, fault=50.0)
    model = HealthyEngineModel().fit(pd.concat([healthy, worn], ignore_index=True))
    assert model.residuals(healthy)[SENSORS].abs().to_numpy().max() < 0.1
    assert np.allclose(model.residuals(worn)[SENSORS].to_numpy(), 50.0, atol=0.1)


def test_keeps_other_columns_and_leaves_input_unchanged() -> None:
    table = _table()
    before = table.copy()
    residuals = HealthyEngineModel().fit(table).residuals(table)
    assert list(residuals.columns) == list(table.columns)
    pd.testing.assert_frame_equal(
        residuals[["unit", "cycle", "health_state"]], table[["unit", "cycle", "health_state"]]
    )
    pd.testing.assert_frame_equal(table, before)


def test_refuses_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        HealthyEngineModel().fit(_table().drop(columns=["T50"]))


def test_refuses_table_without_healthy_rows() -> None:
    with pytest.raises(ValueError, match="no healthy"):
        HealthyEngineModel().fit(_table(health_state=0))


def test_refuses_use_before_fit(tmp_path: Path) -> None:
    model = HealthyEngineModel()
    with pytest.raises(RuntimeError):
        model.residuals(_table())
    with pytest.raises(RuntimeError):
        model.save(tmp_path / "model.joblib")


def test_save_and_load_give_the_same_residuals(tmp_path: Path) -> None:
    table = _table()
    model = HealthyEngineModel().fit(table)
    path = tmp_path / "v1" / "healthy_engine.joblib"
    model.save(path)
    loaded = HealthyEngineModel.load(path)
    pd.testing.assert_frame_equal(model.residuals(table), loaded.residuals(table))


def test_64_bit_input_gives_exactly_the_32_bit_residuals() -> None:
    """The API sends 64-bit numbers; the model learned from 32-bit data. Both must agree."""
    seconds = _table().astype({c: "float32" for c in CONDITIONS + SENSORS})
    model = HealthyEngineModel().fit(seconds)
    wide = seconds.astype({c: "float64" for c in CONDITIONS + SENSORS})
    pd.testing.assert_frame_equal(model.residuals(wide), model.residuals(seconds))


def test_residuals_do_not_depend_on_how_many_moments_are_computed_together() -> None:
    """One engine in an API request must get exactly the residuals of the whole-fleet run."""
    seconds = pd.concat([_table(seed=s) for s in range(40)], ignore_index=True)
    seconds = seconds.astype({c: "float32" for c in CONDITIONS + SENSORS})
    model = HealthyEngineModel().fit(seconds)
    together = model.residuals(seconds)
    for start, stop in [(0, 1), (0, 500), (7_321, 9_000), (15_000, 20_000)]:
        alone = model.residuals(seconds.iloc[start:stop])
        pd.testing.assert_frame_equal(alone, together.iloc[start:stop])
