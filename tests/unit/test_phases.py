"""Unit tests for the flight-phase features, on a hand-made flight."""

import numpy as np
import pandas as pd
import pytest

from aerowatch.features.condition_norm import SENSORS
from aerowatch.features.phases import add_phase_means, phase_means


def _flight(unit: int = 1, cycle: int = 1) -> pd.DataFrame:
    """One flight, 9 moments: climb (alt 0, 4, 8), cruise (10, 10, 9.5, 10), descent (5, 0).
    T50 reads 1 in climb, 2 in cruise, 3 in descent; other sensors read 0."""
    alt = [0, 4, 8, 10, 10, 9.5, 10, 5, 0]
    seconds = pd.DataFrame({"file": "DS99", "unit": unit, "cycle": cycle, "alt": alt})
    seconds["t"] = np.arange(len(alt)) * 10
    for sensor in SENSORS:
        seconds[sensor] = 0.0
    seconds["T50"] = [1, 1, 1, 2, 2, 2, 2, 3, 3]
    return seconds


def test_phase_means_match_hand_computed_values() -> None:
    row = phase_means(_flight()).iloc[0]
    assert row["T50_climb"] == pytest.approx(1.0)
    assert row["T50_cruise"] == pytest.approx(2.0)
    assert row["T50_descent"] == pytest.approx(3.0)
    assert row["T24_cruise"] == pytest.approx(0.0)


def test_a_dip_inside_cruise_counts_as_cruise() -> None:
    seconds = _flight()
    seconds.loc[5, "alt"] = 7.0  # below 90% of the peak, but between cruise moments
    assert phase_means(seconds).iloc[0]["T50_cruise"] == pytest.approx(2.0)


def test_adds_42_columns_to_the_flight_rows() -> None:
    seconds = pd.concat([_flight(cycle=1), _flight(cycle=2)], ignore_index=True)
    flights = pd.DataFrame({"file": "DS99", "unit": 1, "cycle": [1, 2], "other": [7, 8]})
    result = add_phase_means(flights, seconds)
    assert result.shape == (2, 4 + 42)
    assert result["other"].tolist() == [7, 8]


def test_refuses_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        phase_means(_flight().drop(columns=["alt"]))
