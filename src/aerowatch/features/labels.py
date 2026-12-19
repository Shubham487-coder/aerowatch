"""RUL label (piece-wise): flat while the engine is healthy, then the real RUL counting down.

While healthy (health_state = 1) no sensor can show how long until wear starts, so the label is
capped at the RUL of the engine's first worn flight ("at least this many flights").
From the first worn flight on, label = real RUL. Raw rul is kept; report errors on both.
Needs the engine's health labels, so only for engines that have finished (their answers are in).
"""

import pandas as pd


def add_rul_label(flights: pd.DataFrame) -> pd.DataFrame:
    """Add rul_label = min(rul, RUL at the engine's first worn flight)."""
    missing = {"file", "unit", "cycle", "health_state", "rul"} - set(flights.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    result = flights.sort_values(["file", "unit", "cycle"]).reset_index(drop=True)
    worn_rul = result["rul"].where(result["health_state"] == 0)
    onset_rul = worn_rul.groupby([result["file"], result["unit"]]).transform("max")
    if onset_rul.isna().any():
        raise ValueError("an engine has no worn flight: it has not finished, so no label")
    result["rul_label"] = result["rul"].clip(upper=onset_rul).astype("int16")
    return result
