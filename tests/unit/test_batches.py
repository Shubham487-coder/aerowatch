"""Unit tests for the weekly slicer, on a tiny fake calendar and moments file."""

from pathlib import Path

import pandas as pd
import pytest

from aerowatch.data.batches import moments_for_week


def _calendar() -> pd.DataFrame:
    """Engine A: flights 1-2 in week 1, flights 3-4 in week 2. Engine B: flight 1 in week 2,
    flight 2 in week 3."""
    return pd.DataFrame(
        {
            "engine": ["A", "A", "A", "A", "B", "B"],
            "cycle": [1, 2, 3, 4, 1, 2],
            "week": [1, 1, 2, 2, 2, 3],
        }
    )


def _moments_file(folder: Path, calendar: pd.DataFrame) -> Path:
    """3 moments per flight, saved as a parquet file."""
    moments = calendar.loc[calendar.index.repeat(3)].reset_index(drop=True)
    moments["t"] = [0, 10, 20] * len(calendar)
    path = folder / "moments.parquet"
    moments.to_parquet(path, index=False)
    return path


def test_week_two_gives_history_and_this_week_but_no_future(tmp_path: Path) -> None:
    calendar = _calendar()
    result = moments_for_week(2, calendar, _moments_file(tmp_path, calendar))
    assert result["week"].max() == 2
    flights = result[["engine", "cycle", "this_week"]].drop_duplicates()
    assert set(map(tuple, flights.values.tolist())) == {
        ("A", 1, False),
        ("A", 2, False),
        ("A", 3, True),
        ("A", 4, True),
        ("B", 1, True),
    }


def test_every_flight_is_this_week_exactly_once(tmp_path: Path) -> None:
    calendar = _calendar()
    path = _moments_file(tmp_path, calendar)
    seen = []
    for week in sorted(calendar["week"].unique()):
        result = moments_for_week(int(week), calendar, path)
        seen += (
            result.loc[result["this_week"], ["engine", "cycle"]].drop_duplicates().values.tolist()
        )
    assert sorted(map(tuple, seen)) == sorted(
        map(tuple, calendar[["engine", "cycle"]].values.tolist())
    )


def test_refuses_week_without_flights(tmp_path: Path) -> None:
    calendar = _calendar()
    with pytest.raises(ValueError, match="no flights"):
        moments_for_week(9, calendar, _moments_file(tmp_path, calendar))


def test_refuses_moments_file_that_does_not_match_calendar(tmp_path: Path) -> None:
    calendar = _calendar()
    path = _moments_file(tmp_path, calendar[calendar["cycle"] != 4])  # flight A/4 missing
    with pytest.raises(ValueError, match="rebuild"):
        moments_for_week(2, calendar, path)
