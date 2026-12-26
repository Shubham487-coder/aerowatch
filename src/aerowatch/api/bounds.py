"""One type per measurement a request carries, with its unit and wide physical limits.

Each limit is 0 to twice the largest value in the 9 data files (docs/data/ranges.csv), so any
plausible reading passes and only broken data (a wrong unit, a sensor stuck at a huge value, a
negative pressure) is refused. NaN and infinity are refused everywhere. Strict data-quality
checks belong to Phase 5 (Great Expectations), not the API: in the previous project the API used
the data's exact min and max, and one unusual reading failed a whole batch.
The limits show in /docs, next to each field.
"""

from typing import Annotated

from pydantic import Field


def _reading(largest: float, unit: str, meaning: str) -> object:
    """Field rules for one moment's value: 0 <= value <= 2 x largest real value, finite."""
    return Field(
        ge=0, le=round(2 * largest, 3), allow_inf_nan=False, description=f"{meaning} ({unit})"
    )


# ---------- time within the flight ----------
Seconds = Annotated[
    float, Field(ge=0, le=100_000, allow_inf_nan=False, description="seconds since take-off")
]

# ---------- flight conditions (W) ----------
Altitude = Annotated[float, _reading(35_033, "ft", "altitude")]
Mach = Annotated[float, _reading(0.749, "fraction of the speed of sound", "speed")]
ThrottleAngle = Annotated[float, _reading(88.77, "%", "throttle resolver angle")]
FanInletTemp = Annotated[float, _reading(534.4, "°R", "total temperature at fan inlet")]

# ---------- sensors (X_s) ----------
LpcOutletTemp = Annotated[float, _reading(637.1, "°R", "total temperature at LPC outlet")]
HpcOutletTemp = Annotated[float, _reading(1548.0, "°R", "total temperature at HPC outlet")]
HptOutletTemp = Annotated[float, _reading(2006.1, "°R", "total temperature at HPT outlet")]
LptOutletTemp = Annotated[float, _reading(1374.8, "°R", "total temperature at LPT outlet")]
BypassPressure = Annotated[float, _reading(20.45, "psia", "total pressure in bypass duct")]
FanInletPressure = Annotated[float, _reading(15.70, "psia", "total pressure at fan inlet")]
FanOutletPressure = Annotated[float, _reading(20.76, "psia", "total pressure at fan outlet")]
LpcOutletPressure = Annotated[float, _reading(26.45, "psia", "total pressure at LPC outlet")]
HpcStaticPressure = Annotated[float, _reading(457.4, "psia", "static pressure at HPC outlet")]
BurnerOutletPressure = Annotated[float, _reading(463.8, "psia", "total pressure at burner outlet")]
LptOutletPressure = Annotated[float, _reading(16.88, "psia", "total pressure at LPT outlet")]
FanSpeed = Annotated[float, _reading(2293.2, "rpm", "physical fan speed")]
CoreSpeed = Annotated[float, _reading(8921.4, "rpm", "physical core speed")]
FuelFlow = Annotated[float, _reading(5.817, "pps", "fuel flow")]

# ---------- one flight's readings: a list of values, one per moment ----------
Moments = Field(min_length=1, description="one value per moment, every 10th second")
