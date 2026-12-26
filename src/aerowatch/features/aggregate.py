"""Flight summariser: one row per flight from the every-10th-second residual table.

For each of the 4 flight conditions (raw) and 14 sensors (residuals from the healthy-engine
model): mean, std, min and max over the flight, i.e. 72 numbers. Plus the flight's length.
health_state and rul are carried along as answers for the RUL label; never use them as inputs.
"""

import pandas as pd

from aerowatch.features.condition_norm import CONDITIONS, SENSORS

FLIGHT_KEYS = ["file", "unit", "cycle"]
PER_FLIGHT = ["flight_class", "health_state", "rul"]  # one value per flight
STATS = ["mean", "std", "min", "max"]


def summarise_flights(seconds: pd.DataFrame) -> pd.DataFrame:
    """One row per flight: identity, flight class, answers, length, and 72 summary numbers."""
    needed = FLIGHT_KEYS + PER_FLIGHT + ["t"] + CONDITIONS + SENSORS
    missing = set(needed) - set(seconds.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    flights = seconds.groupby(FLIGHT_KEYS)
    if (flights[PER_FLIGHT].nunique() > 1).any().any():
        raise ValueError("flight_class, health_state or rul changes inside a flight")

    # Added up in 64-bit, stored in 32-bit like the data: a 32-bit group mean changed in its last
    # digit with how many flights were summarised together (one engine in an API request vs. the
    # whole fleet), which flipped a few tree splits. Now a flight gets the same numbers either way.
    wide = seconds[FLIGHT_KEYS + CONDITIONS + SENSORS].astype(
        {c: "float64" for c in CONDITIONS + SENSORS}
    )
    stats = wide.groupby(FLIGHT_KEYS)[CONDITIONS + SENSORS].agg(STATS).astype("float32")
    stats.columns = [f"{signal}_{stat}" for signal, stat in stats.columns]
    summary = pd.concat(
        [flights[PER_FLIGHT].first(), flights["t"].max().rename("flight_seconds"), stats],
        axis=1,
    )
    return summary.reset_index()
