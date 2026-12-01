"""Drift study, part 3a: which engine parts really wore out, measured from the hidden health values (T).

T is never a model input. Here it only sorts engines into groups for the study,
like a repair-shop report written after an engine is removed.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_FILE = Path("docs/data/health_changes.csv")


def to_text(raw: np.ndarray) -> list[str]:
    """Turn the names stored in the file into normal text."""
    return [n.decode().strip() if isinstance(n, bytes) else str(n).strip() for n in raw]


def engine_changes(path: Path) -> pd.DataFrame:
    """For every engine in one file: how much each health value changed from first to last second."""
    tables = []
    with h5py.File(path, "r") as file:
        health_names = to_text(file["T_var"][()])
        label_names = to_text(file["A_var"][()])
        if len(health_names) != 10:
            raise ValueError(f"{path.name}: expected 10 health values, found {len(health_names)}")
        for split in ["dev", "test"]:
            labels = pd.DataFrame(file[f"A_{split}"][()], columns=label_names)
            health = pd.DataFrame(file[f"T_{split}"][()], columns=health_names)
            if health.isna().any().any():
                raise ValueError(f"{path.name}/T_{split}: contains empty values")
            health["unit"] = labels["unit"].astype(int).to_numpy()
            change = health.groupby("unit").last() - health.groupby("unit").first()
            change.insert(0, "split", split)
            change.insert(0, "file", path.stem.replace("N-CMAPSS_", ""))
            tables.append(change.reset_index())
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    """Measure all files, save the per-engine table and print a summary per file."""
    files = sorted(p for p in RAW_DIR.glob("*.h5") if "DS08d" not in p.name)
    if len(files) != 9:
        raise RuntimeError(f"Expected 9 files, found {len(files)}: {[p.name for p in files]}")

    table = pd.concat([engine_changes(p) for p in files], ignore_index=True)
    health_cols = [c for c in table.columns if c not in ("file", "split", "unit")]
    table = table[["file", "split", "unit", *health_cols]]
    if len(table) != 99:
        raise RuntimeError(f"Expected 99 engines, found {len(table)}")
    table.to_csv(OUT_FILE, index=False, float_format="%.6g")

    biggest = table.groupby("file")[health_cols].agg(lambda s: s.abs().max())
    pd.set_option("display.width", 250)
    print("Biggest change of each health value in each file (0 = that part never changed):\n")
    print(biggest.round(4).to_string())
    print(f"\nSaved {len(table)} engines to {OUT_FILE}")


if __name__ == "__main__":
    main()
