"""Wide physical limits for every measurement a request carries.

Each limit is 0 to twice the largest value in the 9 data files (docs/data/ranges.csv), so any
plausible reading passes and only broken data (a wrong unit, a sensor stuck at a huge value, a
negative pressure) is refused. Strict data-quality checks belong to Phase 5, not the API.
"""

from aerowatch.features.condition_norm import CONDITIONS, SENSORS

_LARGEST = {
    "alt": 35_033,
    "Mach": 0.749,
    "TRA": 88.77,
    "T2": 534.4,
    "T24": 637.1,
    "T30": 1548.0,
    "T48": 2006.1,
    "T50": 1374.8,
    "P15": 20.45,
    "P2": 15.70,
    "P21": 20.76,
    "P24": 26.45,
    "Ps30": 457.4,
    "P40": 463.8,
    "P50": 16.88,
    "Nf": 2293.2,
    "Nc": 8921.4,
    "Wf": 5.817,
}
LIMITS: dict[str, tuple[float, float]] = {name: (0.0, 2 * top) for name, top in _LARGEST.items()}
MEASUREMENTS = CONDITIONS + SENSORS
assert set(LIMITS) == set(MEASUREMENTS)  # noqa: S101  (fails at import if a name is missing)
