"""Weekly slicer: the moments the weekly pipeline needs for one calendar week.

Returns every moment of the flights arriving in the week, plus the earlier flights of the same
engines (needed for wear trends). Never returns anything from a later week.
Reads data/processed/moments.parquet (made once by scripts/build_moments.py).
"""

from pathlib import Path

import pandas as pd

MOMENTS_FILE = Path("data/processed/moments.parquet")


def moments_for_week(
    week: int, schedule: pd.DataFrame, path: str | Path = MOMENTS_FILE
) -> pd.DataFrame:
    """Moments of every engine flying in `week`, with its earlier flights.
    Column this_week is True for the flights that arrive in this week."""
    arriving = schedule[schedule["week"] == week]
    if arriving.empty:
        raise ValueError(f"no flights scheduled in week {week}")

    engines = arriving["engine"].unique().tolist()
    moments = pd.read_parquet(path, filters=[("engine", "in", engines), ("week", "<=", week)])
    moments["this_week"] = moments["week"] == week

    found = set(
        zip(
            moments.loc[moments["this_week"], "engine"],
            moments.loc[moments["this_week"], "cycle"],
            strict=True,
        )
    )
    expected = set(zip(arriving["engine"], arriving["cycle"], strict=True))
    if found != expected:
        raise ValueError(f"week {week}: moments file does not match the calendar; rebuild it")
    return moments
