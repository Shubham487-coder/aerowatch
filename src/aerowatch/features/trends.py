"""Wear-trend features: how each sensor's residual developed over the engine's recent flights.

For each sensor, from the flight summary column <sensor>_mean:
- <sensor>_mean_avg5: average over the last 5 flights (level of wear, less noise)
- <sensor>_slope10:   change per flight over the last 10 flights (speed of wear)
Only the current and earlier flights of the same engine are used, never later ones.
"""

import numpy as np
import pandas as pd

from aerowatch.features.condition_norm import SENSORS

AVG_FLIGHTS = 5
SLOPE_FLIGHTS = 10


def _slope(values: np.ndarray) -> float:
    """Slope of the best straight line through the values (change per flight)."""
    return float(np.polyfit(np.arange(len(values)), values, 1)[0])


def add_trends(flights: pd.DataFrame) -> pd.DataFrame:
    """Add 28 trend columns to the one-row-per-flight table, per engine, looking back only."""
    missing = {"file", "unit", "cycle"} | {f"{s}_mean" for s in SENSORS}
    missing -= set(flights.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    result = flights.sort_values(["file", "unit", "cycle"]).reset_index(drop=True)
    engines = result.groupby(["file", "unit"], sort=False)
    for sensor in SENSORS:
        column = engines[f"{sensor}_mean"]
        result[f"{sensor}_mean_avg5"] = column.transform(
            lambda v: v.rolling(AVG_FLIGHTS, min_periods=1).mean()
        )
        result[f"{sensor}_slope10"] = column.transform(
            lambda v: v.rolling(SLOPE_FLIGHTS, min_periods=2).apply(_slope, raw=True)
        ).fillna(0.0)
    return result
