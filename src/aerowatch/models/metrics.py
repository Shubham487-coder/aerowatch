"""How good a RUL model is: the numbers every model version is judged by.

All take the real RUL and the model's values for the same flights. Errors are middle - real, so a
positive error means "predicted more life than the engine had" (too late, the dangerous side).
"""

import numpy as np
import numpy.typing as npt

Values = npt.ArrayLike


def _error(middle: Values, real: Values) -> np.ndarray:
    error: np.ndarray = np.asarray(middle, dtype=float) - np.asarray(real, dtype=float)
    return error


def rmse(middle: Values, real: Values) -> float:
    """Root mean squared error: big misses count much more than small ones."""
    return float(np.sqrt(np.mean(_error(middle, real) ** 2)))


def mae(middle: Values, real: Values) -> float:
    """Mean absolute error: the average size of a miss."""
    return float(np.mean(np.abs(_error(middle, real))))


def typical_miss(middle: Values, real: Values) -> float:
    """Median absolute error: half of all misses are smaller than this."""
    return float(np.median(np.abs(_error(middle, real))))


def bias(middle: Values, real: Values) -> float:
    """Mean error: above 0 = too late on average, below 0 = too early."""
    return float(np.mean(_error(middle, real)))


def nasa_score(middle: Values, real: Values) -> float:
    """PHM 2021 challenge: mean of exp(a * |miss|) - 1; a = 1/10 if too late, 1/13 if too early."""
    error = _error(middle, real)
    a = np.where(error > 0, 1 / 10, 1 / 13)
    return float(np.mean(np.exp(a * np.abs(error)) - 1))


def challenge_score(middle: Values, real: Values) -> float:
    """PHM 2021 challenge score: 0.5 x RMSE + 0.5 x NASA score (lower is better)."""
    return 0.5 * rmse(middle, real) + 0.5 * nasa_score(middle, real)


def coverage(low: Values, high: Values, real: Values) -> float:
    """Share of flights whose real RUL lies inside low-high (goal: 0.80)."""
    real = np.asarray(real, dtype=float)
    inside = (real >= np.asarray(low, dtype=float)) & (real <= np.asarray(high, dtype=float))
    return float(np.mean(inside))


def width(low: Values, high: Values) -> float:
    """Average width of the low-high range, in flights."""
    return float(np.mean(np.asarray(high, dtype=float) - np.asarray(low, dtype=float)))
