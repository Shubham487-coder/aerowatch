"""Flight-phase features: each sensor's average residual in climb, cruise and descent.

Wear shows differently in each part of a flight, so one average over the whole flight hides some
of it. Cruise = the moments flown at 90% or more of the flight's highest altitude (plus any dips
between the first and last such moment); climb = before cruise; descent = after cruise.
For each of the 14 sensors: <sensor>_climb, <sensor>_cruise, <sensor>_descent (42 columns).
A flight with no moments in a phase gets an empty value there (the model handles empty values).
"""

import numpy as np
import pandas as pd

from aerowatch.features.condition_norm import SENSORS

FLIGHT_KEYS = ["file", "unit", "cycle"]
CRUISE_SHARE = 0.9
PHASES = ["climb", "cruise", "descent"]
COLUMNS = [f"{sensor}_{phase}" for sensor in SENSORS for phase in PHASES]


def phase_means(seconds: pd.DataFrame) -> pd.DataFrame:
    """One row per flight: the flight keys and each sensor's mean residual per phase."""
    missing = set(FLIGHT_KEYS + ["t", "alt"] + SENSORS) - set(seconds.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    flight = [seconds[k] for k in FLIGHT_KEYS]
    peak = seconds.groupby(FLIGHT_KEYS)["alt"].transform("max")
    cruise = seconds["alt"] >= CRUISE_SHARE * peak
    cruise_t = seconds["t"].where(cruise)
    first = cruise_t.groupby(flight).transform("min")
    last = cruise_t.groupby(flight).transform("max")
    phase = np.select(
        [cruise, seconds["t"] < first, seconds["t"] > last],
        ["cruise", "climb", "descent"],
        default="cruise",
    )
    # 64-bit sums, 32-bit result: the same flight gets the same numbers however it is batched
    wide = seconds[FLIGHT_KEYS + SENSORS].astype({c: "float64" for c in SENSORS})
    means = wide.assign(phase=phase).groupby([*FLIGHT_KEYS, "phase"])[SENSORS].mean()
    means = means.astype("float32")
    means = means.unstack("phase")
    means.columns = [f"{sensor}_{p}" for sensor, p in means.columns]
    # always all 42 columns, even if no flight here has a phase (empty values then)
    return means.reindex(columns=COLUMNS).reset_index()


def add_phase_means(flights: pd.DataFrame, seconds: pd.DataFrame) -> pd.DataFrame:
    """Add the 42 phase columns to the one-row-per-flight table (same flights, same order)."""
    return flights.merge(phase_means(seconds), on=FLIGHT_KEYS)
