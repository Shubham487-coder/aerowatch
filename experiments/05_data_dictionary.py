"""Find the true lowest and highest value of every measurement (the hard limits).

The result is the 'normal range' for the data dictionary and, later, for the data guard.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_FILE = Path("docs/data/ranges.csv")
GROUPS = ["W", "X_s", "Y"]


def read_drawer(file: h5py.File, group: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return the column names and the lowest and highest value of each column in one drawer."""
    parts = [f"{group}_dev", f"{group}_test"]
    missing = [part for part in parts if part not in file]
    if missing:
        raise KeyError(f"{file.filename}: drawer(s) {missing} not found")

    if group == "Y":
        names = ["RUL"]
    else:
        raw_names = file[f"{group}_var"][()]
        names = [n.decode().strip() if isinstance(n, bytes) else str(n).strip() for n in raw_names]

    lows, highs = [], []
    for part in parts:
        values = file[part][()]
        if values.shape[1] != len(names):
            raise ValueError(
                f"{file.filename}/{part}: {values.shape[1]} columns, expected {len(names)}"
            )
        if np.isnan(values).any():
            raise ValueError(f"{file.filename}/{part}: contains empty values")
        lows.append(values.min(axis=0))
        highs.append(values.max(axis=0))

    return names, np.minimum(*lows), np.maximum(*highs)


def collect_ranges() -> pd.DataFrame:
    """Measure every drawer in every file and combine the results into one table."""
    files = sorted(p for p in RAW_DIR.glob("*.h5") if "DS08d" not in p.name)
    if len(files) != 9:
        raise RuntimeError(f"Expected 9 files, found {len(files)}: {[p.name for p in files]}")

    record: dict[tuple[str, str], list[float]] = {}
    for path in files:
        print(f"Reading {path.name} ...")
        with h5py.File(path, "r") as file:
            for group in GROUPS:
                names, lows, highs = read_drawer(file, group)
                for name, low, high in zip(names, lows, highs, strict=True):
                    key = (group, name)
                    if key not in record:
                        record[key] = [float(low), float(high)]
                    else:
                        record[key][0] = min(record[key][0], float(low))
                        record[key][1] = max(record[key][1], float(high))

    if len(record) != 19:
        raise RuntimeError(f"Expected 19 measurements (4 W + 14 X_s + 1 RUL), found {len(record)}")

    rows = [(group, name, low, high) for (group, name), (low, high) in record.items()]
    return pd.DataFrame(rows, columns=["group", "name", "true_min", "true_max"])


def main() -> None:
    """Measure everything, add the fence, save the table and print it."""
    table = collect_ranges()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_FILE, index=False, float_format="%.6g")
    print(table.to_string(index=False))
    print(f"\nSaved {len(table)} rows to {OUT_FILE}")


if __name__ == "__main__":
    main()
