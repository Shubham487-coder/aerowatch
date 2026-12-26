"""Unit tests for the version calendar, on a hand-made schedule."""

import pandas as pd
import pytest

from aerowatch.data.versions import version_at, versions_from


def _schedule(stage_b_last_week: int) -> pd.DataFrame:
    rows = [
        ("e1", "dev", "start", "initial_training", 0, 10),
        ("e2", "dev", "start", "other", 0, 12),
        ("e3", "dev", "b", "other", 20, stage_b_last_week),
        ("j1", "test", "b", "other", 20, 40),
    ]
    out = []
    for engine, split, stage, role, first, last in rows:
        for week in (first, last):
            out.append(
                {"engine": engine, "split": split, "stage": stage, "role": role, "week": week}
            )
    return pd.DataFrame(out)


def test_versions_grow_stage_by_stage_and_never_include_test_engines() -> None:
    versions = versions_from(_schedule(stage_b_last_week=25))
    assert versions == {1: {"e1"}, 2: {"e1", "e2", "e3"}}


def test_an_unfinished_engine_is_refused() -> None:
    with pytest.raises(ValueError, match="not finished"):
        versions_from(_schedule(stage_b_last_week=31))  # version 2 is promoted in week 30


def test_version_at_week() -> None:
    assert [version_at(w) for w in (0, 29, 30, 100, 101, 500)] == [1, 1, 2, 6, 7, 7]
