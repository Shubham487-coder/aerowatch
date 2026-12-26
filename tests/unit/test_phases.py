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


def test_all_42_columns_even_when_no_flight_has_a_climb() -> None:
    seconds = _flight()
    seconds["alt"] = 10.0  # the whole flight at cruise height: no climb, no descent
    result = phase_means(seconds)
    assert result.shape == (1, 3 + 42)
    assert result["T50_climb"].isna().all()
    assert result["T50_cruise"].iloc[0] == pytest.approx(seconds["T50"].mean())


def test_a_flight_gets_the_same_phase_means_alone_or_within_a_big_fleet() -> None:
    """In an API request one engine is summarised alone; in training, the whole fleet."""
    rng = np.random.default_rng(3)
    moments, flights = 600, 30 * 10
    climb, cruise = np.linspace(0, 30_000, 150), np.full(300, 30_000.0)
    profile = np.concatenate([climb, cruise, climb[::-1]])
    fleet = pd.DataFrame(
        {
            "file": "DS99",
            "unit": np.repeat(np.arange(1, 31), 10 * moments),
            "cycle": np.tile(np.repeat(np.arange(1, 11), moments), 30),
            "t": np.tile(np.arange(moments) * 10, flights),
            "alt": np.tile(profile, flights).astype("float32"),
        }
    )
    for i, sensor in enumerate(SENSORS):
        noise = rng.normal(100 * (i + 1), 10 * (i + 1), moments * flights)
        fleet[sensor] = noise.astype("float32")
    together = phase_means(fleet)
    for unit in (1, 17, 30):
        alone = phase_means(fleet[fleet["unit"] == unit])
        expected = together[together["unit"] == unit].reset_index(drop=True)
        pd.testing.assert_frame_equal(alone, expected, check_exact=True)
