"""Unit tests for the own-baseline features, on hand-made engines."""

import numpy as np
import pandas as pd
import pytest

from aerowatch.features.condition_norm import SENSORS
from aerowatch.features.own_baseline import add_own_baseline


def _flights(unit: int = 1, n: int = 15) -> pd.DataFrame:
    """One engine, n flights; T50_mean reads 1, 2, 3, ... (other sensors stay 0)."""
    table = pd.DataFrame({"file": "DS99", "unit": unit, "cycle": np.arange(1, n + 1)})
    for sensor in SENSORS:
        table[f"{sensor}_mean"] = 0.0
    table["T50_mean"] = np.arange(1, n + 1, dtype=float)
    return table


def test_values_match_hand_computed_ones() -> None:
    result = add_own_baseline(_flights())
    assert result.loc[0, "T50_vs_own"] == pytest.approx(0.0)  # flight 1: its own normal
    assert result.loc[2, "T50_vs_own"] == pytest.approx(1.0)  # flight 3: 3 - mean(1, 2, 3)
    assert result.loc[11, "T50_vs_own"] == pytest.approx(6.5)  # flight 12: 12 - mean(1..10)
    assert result.loc[14, "T50_vs_own"] == pytest.approx(9.5)  # flight 15: normal stays fixed


def test_never_looks_into_the_future() -> None:
    normal = add_own_baseline(_flights())
    changed = _flights()
    changed.loc[14, "T50_mean"] = 1000.0  # only the last flight changes
    future = add_own_baseline(changed)
    pd.testing.assert_series_equal(normal.loc[:13, "T50_vs_own"], future.loc[:13, "T50_vs_own"])


def test_engines_do_not_mix() -> None:
    both = pd.concat([_flights(unit=1), _flights(unit=2)], ignore_index=True)
    both.loc[both["unit"] == 2, "T50_mean"] += 100.0
    result = add_own_baseline(both)
    pd.testing.assert_series_equal(
        result.loc[result["unit"] == 1, "T50_vs_own"].reset_index(drop=True),
        result.loc[result["unit"] == 2, "T50_vs_own"].reset_index(drop=True),
    )


def test_input_order_does_not_matter() -> None:
    table = _flights()
    shuffled = table.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(add_own_baseline(table), add_own_baseline(shuffled))


def test_refuses_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        add_own_baseline(_flights().drop(columns=["T50_mean"]))
