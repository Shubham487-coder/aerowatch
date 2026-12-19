"""Unit tests for the wear-trend features, on hand-made engines."""

import numpy as np
import pandas as pd
import pytest

from aerowatch.features.condition_norm import SENSORS
from aerowatch.features.trends import add_trends


def _flights(unit: int = 1, n: int = 10) -> pd.DataFrame:
    """One engine, n flights; T50_mean climbs 0, 1, 2, ... (other sensors stay 0)."""
    table = pd.DataFrame({"file": "DS99", "unit": unit, "cycle": np.arange(1, n + 1)})
    for sensor in SENSORS:
        table[f"{sensor}_mean"] = 0.0
    table["T50_mean"] = np.arange(n, dtype=float)
    return table


def test_average_and_slope_match_hand_computed_values() -> None:
    result = add_trends(_flights())
    assert result.loc[4, "T50_mean_avg5"] == pytest.approx(2.0)  # flight 5: mean of 0..4
    assert result.loc[9, "T50_mean_avg5"] == pytest.approx(7.0)  # flight 10: mean of 5..9
    assert result.loc[0, "T50_slope10"] == 0.0  # flight 1: no trend known yet
    assert np.allclose(result.loc[1:, "T50_slope10"], 1.0)  # rises 1 per flight


def test_never_looks_into_the_future() -> None:
    normal = add_trends(_flights())
    changed = _flights()
    changed.loc[9, "T50_mean"] = 1000.0  # only the last flight changes
    future = add_trends(changed)
    columns = ["T50_mean_avg5", "T50_slope10"]
    pd.testing.assert_frame_equal(normal.loc[:8, columns], future.loc[:8, columns])


def test_engines_do_not_mix() -> None:
    both = pd.concat([_flights(unit=1), _flights(unit=2)], ignore_index=True)
    both.loc[both["unit"] == 2, "T50_mean"] += 100.0
    result = add_trends(both)
    first_of_engine_2 = result[(result["unit"] == 2) & (result["cycle"] == 1)].iloc[0]
    assert first_of_engine_2["T50_mean_avg5"] == pytest.approx(100.0)
    assert first_of_engine_2["T50_slope10"] == 0.0


def test_input_order_does_not_matter() -> None:
    table = _flights()
    shuffled = table.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(add_trends(table), add_trends(shuffled))


def test_refuses_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        add_trends(_flights().drop(columns=["T50_mean"]))
