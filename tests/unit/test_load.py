"""Unit tests for the raw loader, on a tiny fake .h5 file built inside each test."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from aerowatch.data.load import load_file

# 2 engines: engine 1 flies a 3-second and a 2-second flight, engine 2 one 4-second flight.
UNIT = [1, 1, 1, 1, 1, 2, 2, 2, 2]
CYCLE = [1, 1, 1, 2, 2, 1, 1, 1, 1]
RUL = [2, 2, 2, 1, 1, 5, 5, 5, 5]


def _make_file(folder: Path, w_names: list[bytes] | None = None) -> Path:
    path = folder / "N-CMAPSS_DS99.h5"
    n = len(UNIT)
    with h5py.File(path, "w") as f:
        for split in ("dev", "test"):
            f[f"A_{split}"] = np.column_stack([UNIT, CYCLE, np.ones(n), np.ones(n)])
            f[f"W_{split}"] = np.arange(n * 4, dtype=float).reshape(n, 4)
            f[f"X_s_{split}"] = np.zeros((n, 2))
            f[f"Y_{split}"] = np.array(RUL, dtype=float).reshape(n, 1)
            f[f"T_{split}"] = np.zeros((n, 1))
        f["A_var"] = np.array([b"unit", b"cycle", b"Fc", b"hs"])
        f["W_var"] = np.array(w_names or [b"alt", b"Mach", b"TRA", b"T2"])
        f["X_s_var"] = np.array([b"T24", b"T30"])
        f["T_var"] = np.array([b"HPT_eff_mod"])
    return path


def test_columns_and_names(tmp_path: Path) -> None:
    table = load_file(_make_file(tmp_path), "dev")
    expected = [
        "file",
        "unit",
        "cycle",
        "flight_class",
        "health_state",
        "t",
        "alt",
        "Mach",
        "TRA",
        "T2",
        "T24",
        "T30",
        "rul",
    ]
    assert list(table.columns) == expected
    assert set(table["file"]) == {"DS99"}
    assert table["rul"].tolist() == RUL


def test_second_counter_restarts_every_flight(tmp_path: Path) -> None:
    table = load_file(_make_file(tmp_path), "dev")
    assert table["t"].tolist() == [0, 1, 2, 0, 1, 0, 1, 2, 3]


def test_keep_every_keeps_order_within_each_flight(tmp_path: Path) -> None:
    table = load_file(_make_file(tmp_path), "dev", keep_every=2)
    assert table["t"].tolist() == [0, 2, 0, 0, 2]
    assert table["cycle"].tolist() == [1, 1, 2, 1, 1]


def test_health_values_only_when_asked(tmp_path: Path) -> None:
    path = _make_file(tmp_path)
    assert "HPT_eff_mod" not in load_file(path, "test").columns
    assert "HPT_eff_mod" in load_file(path, "test", include_health=True).columns


def test_rejects_unknown_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="split"):
        load_file(_make_file(tmp_path), "tset")


def test_rejects_names_that_do_not_match_columns(tmp_path: Path) -> None:
    path = _make_file(tmp_path, w_names=[b"alt", b"Mach", b"TRA"])  # 3 names, 4 columns
    with pytest.raises(ValueError, match="names"):
        load_file(path, "dev")
