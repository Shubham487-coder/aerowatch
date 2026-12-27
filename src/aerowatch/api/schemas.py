"""Request and response models: what /predict accepts and returns.

A request carries, for each engine, its flights so far: every flight column by column (one list
per measurement, every 10th second). The model needs the earlier flights for the trends and the
engine's own normal, and answers for the newest flight.
"""

from datetime import UTC, datetime
from typing import Annotated, Generic, Literal, TypeVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from aerowatch import __version__
from aerowatch.api import bounds as b
from aerowatch.api.log_setup import request_id as current_request_id
from aerowatch.features.condition_norm import CONDITIONS, SENSORS

T = TypeVar("T")

Status = Literal["CRITICAL", "WARNING", "MONITOR", "EARLY_WEAR"]
Answer = Literal["newest", "all"]
MEASUREMENTS = CONDITIONS + SENSORS


# ---------- the envelope every endpoint returns ----------
class APIResponse(BaseModel, Generic[T]):
    """status is "success" (data set) or "error" (error set)."""

    status: Literal["success", "error"] = "success"
    data: T | None = None
    error: str | None = None
    request_id: str | None = Field(default_factory=lambda: current_request_id.get())
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    version: str = __version__

    @classmethod
    def ok(cls, data: T) -> "APIResponse[T]":
        return cls(status="success", data=data)

    @classmethod
    def failure(cls, error: str, request_id: str | None = None) -> "APIResponse[None]":
        found = request_id or current_request_id.get()
        return APIResponse[None](status="error", error=error, request_id=found)


# ---------- request ----------
class Flight(BaseModel):
    """One flight: its number, class, and every-10th-second readings, column by column.

    Every value is checked against its own type (unit, limits, finite) in bounds.py; the lists
    must all have the same length and the time must run forward.
    """

    model_config = ConfigDict(strict=True, frozen=True)

    cycle: int = Field(ge=1, le=10_000, description="flight number of this engine, from 1")
    flight_class: Literal[1, 2, 3] = Field(description="1 short, 2 medium, 3 long")
    t: Annotated[list[b.Seconds], b.Moments]
    alt: Annotated[list[b.Altitude], b.Moments]
    Mach: Annotated[list[b.Mach], b.Moments]
    TRA: Annotated[list[b.ThrottleAngle], b.Moments]
    T2: Annotated[list[b.FanInletTemp], b.Moments]
    T24: Annotated[list[b.LpcOutletTemp], b.Moments]
    T30: Annotated[list[b.HpcOutletTemp], b.Moments]
    T48: Annotated[list[b.HptOutletTemp], b.Moments]
    T50: Annotated[list[b.LptOutletTemp], b.Moments]
    P15: Annotated[list[b.BypassPressure], b.Moments]
    P2: Annotated[list[b.FanInletPressure], b.Moments]
    P21: Annotated[list[b.FanOutletPressure], b.Moments]
    P24: Annotated[list[b.LpcOutletPressure], b.Moments]
    Ps30: Annotated[list[b.HpcStaticPressure], b.Moments]
    P40: Annotated[list[b.BurnerOutletPressure], b.Moments]
    P50: Annotated[list[b.LptOutletPressure], b.Moments]
    Nf: Annotated[list[b.FanSpeed], b.Moments]
    Nc: Annotated[list[b.CoreSpeed], b.Moments]
    Wf: Annotated[list[b.FuelFlow], b.Moments]

    @model_validator(mode="after")
    def lists_match_and_time_runs_forward(self) -> "Flight":
        moments = len(self.t)
        for name in MEASUREMENTS:
            count = len(getattr(self, name))
            if count != moments:
                raise ValueError(f"{name}: {count} values, but t has {moments}")
        if (np.diff(self.t) <= 0).any():
            raise ValueError("t must increase from one moment to the next")
        return self


class Engine(BaseModel):
    """One engine and its flights so far (all of them, for trends and its own normal)."""

    model_config = ConfigDict(strict=True, frozen=True)

    file: str = Field(
        min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_-]+$", description="data file, e.g. DS02"
    )
    unit: int = Field(ge=1, le=10_000, description="engine number within the file")
    flights: list[Flight] = Field(min_length=1)

    @model_validator(mode="after")
    def history_is_complete(self) -> "Engine":
        """The model looks back over earlier flights (trends, the engine's own normal from its
        first 10 flights), so it needs the whole history: flights 1, 2, ..., n, each once."""
        cycles = [f.cycle for f in self.flights]
        if len(set(cycles)) != len(cycles):
            raise ValueError("each flight number (cycle) may appear only once")
        missing = sorted(set(range(1, max(cycles) + 1)) - set(cycles))
        if missing:
            shown = ", ".join(map(str, missing[:5])) + (" ..." if len(missing) > 5 else "")
            raise ValueError(
                f"send the engine's complete history from flight 1: flights {shown} are missing"
            )
        return self


class PredictRequest(BaseModel):
    """A batch of engines; each gets one prediction, for its newest flight."""

    model_config = ConfigDict(strict=True, frozen=True)

    engines: list[Engine] = Field(min_length=1)

    @model_validator(mode="after")
    def engines_are_unique(self) -> "PredictRequest":
        keys = [(e.file, e.unit) for e in self.engines]
        if len(set(keys)) != len(keys):
            raise ValueError("each engine (file, unit) may appear only once")
        return self


# ---------- responses ----------
class EnginePrediction(BaseModel):
    """Flights left after one flight of one engine: best guess, an 80% range and a status."""

    model_config = ConfigDict(frozen=True)

    file: str
    unit: int
    cycle: int = Field(description="the flight this answer is for")
    rul_low: float = Field(ge=0)
    rul_middle: float = Field(ge=0)
    rul_high: float = Field(ge=0)
    status: Status
    message: str
    model_version: str

    @computed_field(description="rul_high - rul_low, in flights")  # type: ignore[prop-decorator]
    @property
    def range_width(self) -> float:
        return round(self.rul_high - self.rul_low, 1)

    @model_validator(mode="after")
    def range_is_ordered(self) -> "EnginePrediction":
        if not self.rul_low <= self.rul_middle <= self.rul_high:
            raise ValueError("expected rul_low <= rul_middle <= rul_high")
        return self


class Alive(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["alive"]


class HealthStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["ok"]
    model_name: str
    model_alias: str
    model_version: str
    loaded_at: datetime
    uptime_seconds: float = Field(ge=0)


class ReloadResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    previous_version: str
    model_version: str


def _example_flight(cycle: int) -> dict[str, object]:
    """A tiny valid flight (3 moments) for the /docs page."""
    values = {
        "alt": [3000.0, 10000.0, 30000.0], "Mach": [0.3, 0.5, 0.7], "TRA": [80.0, 70.0, 60.0],
        "T2": [520.0, 500.0, 450.0], "T24": [610.0, 590.0, 560.0], "T30": [1500.0, 1450.0, 1350.0],
        "T48": [1900.0, 1800.0, 1600.0], "T50": [1300.0, 1250.0, 1150.0],
        "P15": [20.0, 16.0, 8.0], "P2": [15.0, 12.0, 5.0], "P21": [20.0, 16.0, 8.0],
        "P24": [26.0, 21.0, 10.0], "Ps30": [440.0, 350.0, 160.0], "P40": [450.0, 360.0, 165.0],
        "P50": [16.0, 13.0, 6.0], "Nf": [2200.0, 2150.0, 2000.0], "Nc": [8800.0, 8700.0, 8500.0],
        "Wf": [5.5, 4.5, 2.0],
    }  # fmt: skip
    return {"cycle": cycle, "flight_class": 1, "t": [0.0, 10.0, 20.0]} | values


PREDICT_EXAMPLES = {
    "two flights": {
        "summary": "One engine after its second flight",
        "description": "Real requests carry every 10th second of every flight so far.",
        "value": {
            "engines": [
                {"file": "DS02", "unit": 11, "flights": [_example_flight(1), _example_flight(2)]}
            ]
        },
    }
}
