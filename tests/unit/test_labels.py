"""Unit tests for the piece-wise RUL label, on hand-made engines."""

import pandas as pd
import pytest

from aerowatch.features.labels import add_rul_label


def _engine(unit: int = 1, rul_offset: int = 0) -> pd.DataFrame:
    """6 flights: healthy for 3, then worn; raw RUL 5..0 (plus an optional offset)."""
    return pd.DataFrame(
        {
            "file": "DS99",
            "unit": unit,
            "cycle": [1, 2, 3, 4, 5, 6],
            "health_state": [1, 1, 1, 0, 0, 0],
            "rul": [r + rul_offset for r in [5, 4, 3, 2, 1, 0]],
        }
    )


def test_flat_while_healthy_then_counts_down_to_zero() -> None:
    result = add_rul_label(_engine())
    assert result["rul_label"].tolist() == [2, 2, 2, 2, 1, 0]
    assert result["rul"].tolist() == [5, 4, 3, 2, 1, 0]  # raw RUL kept unchanged


def test_each_engine_gets_its_own_flat_level() -> None:
    both = pd.concat([_engine(unit=1), _engine(unit=2, rul_offset=10)], ignore_index=True)
    result = add_rul_label(both)
    assert result.loc[result["unit"] == 1, "rul_label"].tolist() == [2, 2, 2, 2, 1, 0]
    assert result.loc[result["unit"] == 2, "rul_label"].tolist() == [12, 12, 12, 12, 11, 10]


def test_refuses_engine_that_has_not_finished() -> None:
    unfinished = _engine()
    unfinished["health_state"] = 1  # never worn: its answers are not in yet
    with pytest.raises(ValueError, match="has not finished"):
        add_rul_label(unfinished)


def test_input_order_does_not_matter() -> None:
    table = _engine()
    shuffled = table.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(add_rul_label(table), add_rul_label(shuffled))


def test_refuses_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        add_rul_label(_engine().drop(columns=["health_state"]))
