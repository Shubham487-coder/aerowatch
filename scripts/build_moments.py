"""Build data/processed/moments.parquet once: every 10th second of all 7,473 scheduled flights,
with each flight's calendar week, engine and role attached.

The weekly pipeline reads this file instead of the large .h5 files. It holds raw moments, not
residuals (residuals depend on the model version). Rebuild it if data/schedule.csv changes.
"""

from pathlib import Path

import pandas as pd

from aerowatch.data.load import load_file

RAW_DIR = Path("data/raw")
SCHEDULE_FILE = Path("data/schedule.csv")
OUT_FILE = Path("data/processed/moments.parquet")
KEEP_EVERY = 10
CALENDAR_COLUMNS = ["file", "unit", "cycle", "engine", "split", "role", "stage", "week"]


def main() -> None:
    schedule = pd.read_csv(SCHEDULE_FILE)[CALENDAR_COLUMNS]
    parts = []
    for (name, split), flights in schedule.groupby(["file", "split"]):
        print(f"reading N-CMAPSS_{name}.h5 ({split})")
        moments = load_file(RAW_DIR / f"N-CMAPSS_{name}.h5", split, keep_every=KEEP_EVERY)
        parts.append(moments.merge(flights, on=["file", "unit", "cycle"]))
    table = pd.concat(parts, ignore_index=True)

    n_flights = len(table[["engine", "cycle"]].drop_duplicates())
    n_engines = table["engine"].nunique()
    if n_flights != len(schedule) or n_engines != 99:
        raise ValueError(
            f"expected {len(schedule)} flights and 99 engines, "
            f"got {n_flights} flights and {n_engines} engines"
        )

    table = table.sort_values(["engine", "cycle", "t"]).reset_index(drop=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT_FILE, index=False)
    print(f"saved {OUT_FILE}: {len(table)} moments, {n_flights} flights, {n_engines} engines")


if __name__ == "__main__":
    main()
