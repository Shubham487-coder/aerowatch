"""Read one N-CMAPSS file into a tidy table: one row per second of flight.

This is the only place in the project that reads the raw .h5 files, so training,
the weekly pipeline and retraining all see the data in exactly the same way.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SPLITS = ("dev", "test")
RENAME = {"Fc": "flight_class", "hs": "health_state"}


def _read_drawer(f: h5py.File, drawer: str, split: str) -> pd.DataFrame:
    """Read one drawer (A, W, X_s, T or Y) of one split, with NASA's own column names."""
    values = np.asarray(f[f"{drawer}_{split}"], dtype=np.float32)
    if drawer == "Y":
        names = ["rul"]
    else:
        raw_names = np.ravel(f[f"{drawer}_var"][:])
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in raw_names]
    if values.shape[1] != len(names):
        raise ValueError(f"{drawer}_{split}: {values.shape[1]} columns but {len(names)} names")
    return pd.DataFrame(values, columns=names)


def load_file(
    path: str | Path,
    split: str,
    include_health: bool = False,
    keep_every: int = 1,
) -> pd.DataFrame:
    """Read one N-CMAPSS file (dev or test part) as one row per second of flight.

    Columns: file, unit, cycle, flight_class, health_state, t, the 4 flight conditions,
    the 14 sensors, rul. include_health=True adds the 10 true health values (T): for
    offline checks only, never inside the system. keep_every=10 keeps every 10th second
    of each flight (t = 0, 10, 20, ...).
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if keep_every < 1:
        raise ValueError("keep_every must be 1 or more")
    path = Path(path)

    drawers = ["A", "W", "X_s", "Y"] + (["T"] if include_health else [])
    with h5py.File(path, "r") as f:
        parts = [_read_drawer(f, drawer, split) for drawer in drawers]
    table = pd.concat(parts, axis=1).rename(columns=RENAME)

    id_cols = ["unit", "cycle", "flight_class", "health_state", "rul"]
    if not np.all(table[id_cols] == table[id_cols].round()):
        raise ValueError(f"{path.name}: id columns or rul contain non-whole numbers")
    table[id_cols] = table[id_cols].astype("int16")

    table["t"] = table.groupby(["unit", "cycle"]).cumcount().astype("int32")
    table.insert(0, "file", path.stem.removeprefix("N-CMAPSS_"))

    if keep_every > 1:
        table = table[table["t"] % keep_every == 0].reset_index(drop=True)

    front = ["file", "unit", "cycle", "flight_class", "health_state", "t"]
    return table[front + [c for c in table.columns if c not in front]]
