"""Own-baseline features: how far each sensor has moved from this engine's own normal.

Every engine is built slightly differently, so "normal" differs a little per engine. Its own normal
is the average of <sensor>_mean over its first 10 flights. While an engine is still in its first 10
flights, the average of the flights so far is used. Only the current and earlier flights of the same
engine are used, never later ones.
For each of the 14 sensors: <sensor>_vs_own = <sensor>_mean - own normal (14 columns).
"""

import pandas as pd

from aerowatch.features.condition_norm import SENSORS

ENGINE_KEYS = ["file", "unit"]
BASELINE_FLIGHTS = 10


def add_own_baseline(flights: pd.DataFrame) -> pd.DataFrame:
    """Add the 14 <sensor>_vs_own columns, per engine, looking back only."""
    missing = {*ENGINE_KEYS, "cycle"} | {f"{s}_mean" for s in SENSORS}
    missing -= set(flights.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    table = flights.sort_values([*ENGINE_KEYS, "cycle"]).reset_index(drop=True)
    engine = [table[k] for k in ENGINE_KEYS]
    early = table["cycle"] <= BASELINE_FLIGHTS
    for sensor in SENSORS:
        running = table.groupby(ENGINE_KEYS)[f"{sensor}_mean"].transform(
            lambda v: v.expanding().mean()
        )
        baseline = running.where(early).groupby(engine).ffill()
        table[f"{sensor}_vs_own"] = table[f"{sensor}_mean"] - baseline
    return table
