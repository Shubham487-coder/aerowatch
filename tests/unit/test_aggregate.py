"""Unit tests for the flight summariser, on a tiny hand-made table."""

import numpy as np
import pandas as pd
import pytest

from aerowatch.features.aggregate import summarise_flights
from aerowatch.features.condition_norm import CONDITIONS, SENSORS


def _seconds() -> pd.DataFrame:
    """One engine, two flights: 3 moments then 2 moments. Only T50 has non-zero values."""
    table = pd.DataFrame(
        {
            "file": "DS99",
            "unit": 1,
            "cycle": [1, 1, 1, 2, 2],
            "t": [0, 10, 20, 0, 10],
            "flight_class": 3,
            "health_state": [1, 1, 1, 0, 0],
            "rul": [2, 2, 2, 1, 1],
        }
    )
    for column in CONDITIONS + SENSORS:
        table[column] = 0.0
    table["T50"] = [1.0, 2.0, 3.0, 10.0, 20.0]
    return table


def test_one_row_per_flight_with_the_right_numbers() -> None:
    summary = summarise_flights(_seconds())
    assert summary.shape == (2, 79)
    assert summary["cycle"].tolist() == [1, 2]
    assert summary["T50_mean"].tolist() == [2.0, 15.0]
    assert np.allclose(summary["T50_std"], [1.0, np.sqrt(50)])
    assert summary["T50_min"].tolist() == [1.0, 10.0]
    assert summary["T50_max"].tolist() == [3.0, 20.0]
    assert summary["flight_seconds"].tolist() == [20, 10]
    assert summary["health_state"].tolist() == [1, 0]
    assert summary["rul"].tolist() == [2, 1]


def test_refuses_values_that_change_inside_a_flight() -> None:
    table = _seconds()
    table.loc[1, "rul"] = 5  # RUL jumps in the middle of flight 1
    with pytest.raises(ValueError, match="inside a flight"):
        summarise_flights(table)


def test_refuses_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        summarise_flights(_seconds().drop(columns=["T50"]))


def _big_fleet() -> pd.DataFrame:
    """30 engines x 10 flights x 900 moments of 32-bit readings with realistic sizes."""
    rng = np.random.default_rng(7)
    rows, moments = 300 * 900, 900
    fleet = pd.DataFrame(
        {
            "file": "DS99",
            "unit": np.repeat(np.arange(1, 31), rows // 30),
            "cycle": np.tile(np.repeat(np.arange(1, 11), moments), 30),
            "t": np.tile(np.arange(moments), 300),
            "flight_class": 2,
            "health_state": 1,
            "rul": 50,
        }
    )
    conditions = {"alt": (20_000, 9_000), "Mach": (0.5, 0.15), "TRA": (60, 15), "T2": (500, 30)}
    for name, (centre, spread) in conditions.items():
        fleet[name] = rng.normal(centre, spread, rows).astype("float32")
    for i, sensor in enumerate(SENSORS):
        fleet[sensor] = rng.normal(100 * (i + 1), 10 * (i + 1), rows).astype("float32")
    return fleet


def test_a_flight_gets_the_same_summary_alone_or_within_a_big_fleet() -> None:
    """In an API request one engine is summarised alone; in training, the whole fleet."""
    fleet = _big_fleet()
    together = summarise_flights(fleet)
    for unit in (1, 17, 30):
        alone = summarise_flights(fleet[fleet["unit"] == unit])
        expected = together[together["unit"] == unit].reset_index(drop=True)
        pd.testing.assert_frame_equal(alone, expected, check_exact=True)
