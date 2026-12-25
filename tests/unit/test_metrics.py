"""Unit tests for the model metrics, against values worked out by hand."""

import math

import pytest

from aerowatch.models import metrics

REAL = [10, 20, 30, 40]
MIDDLE = [12, 20, 27, 40]  # misses: +2 (too late), 0, -3 (too early), 0


def test_error_sizes_match_hand_computed_values() -> None:
    assert metrics.rmse(MIDDLE, REAL) == pytest.approx(math.sqrt((4 + 0 + 9 + 0) / 4))
    assert metrics.mae(MIDDLE, REAL) == pytest.approx(5 / 4)
    assert metrics.typical_miss(MIDDLE, REAL) == pytest.approx(1.0)  # median of 0, 0, 2, 3
    assert metrics.bias(MIDDLE, REAL) == pytest.approx(-1 / 4)


def test_nasa_score_punishes_late_more_than_early() -> None:
    late = metrics.nasa_score([15], [10])
    early = metrics.nasa_score([5], [10])
    assert late == pytest.approx(math.exp(5 / 10) - 1)
    assert early == pytest.approx(math.exp(5 / 13) - 1)
    assert late > early
    assert metrics.nasa_score(REAL, REAL) == 0.0


def test_challenge_score_is_half_rmse_plus_half_nasa() -> None:
    expected = 0.5 * metrics.rmse(MIDDLE, REAL) + 0.5 * metrics.nasa_score(MIDDLE, REAL)
    assert metrics.challenge_score(MIDDLE, REAL) == pytest.approx(expected)


def test_coverage_and_width() -> None:
    low, high = [8, 21, 25, 40], [11, 25, 35, 40]  # 10 in, 20 out, 30 in, 40 in (edge counts)
    assert metrics.coverage(low, high, REAL) == pytest.approx(0.75)
    assert metrics.width(low, high) == pytest.approx((3 + 4 + 10 + 0) / 4)
