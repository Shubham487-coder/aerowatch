"""Request and response models: what /predict accepts and returns.

A request carries, for each engine, its flights so far: every flight column by column (one list
per measurement, every 10th second). The model needs the earlier flights for the trends and the
engine's own normal, and answers for the newest flight.
"""

from datetime import UTC, datetime
from typing import Annotated, Generic, Literal, TypeVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aerowatch import __version__
from aerowatch.api.bounds import LIMITS, MEASUREMENTS
from aerowatch.api.log_setup import request_id as current_request_id

T = TypeVar("T")

Status = Literal["CRITICAL", "WARNING", "MONITOR", "EARLY_WEAR"]
Readings = Annotated[list[float], Field(min_length=1, description="one value per moment")]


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
    """One flight: its number, class, and every-10th-second readings, column by column."""

    model_config = ConfigDict(strict=True, frozen=True)

    cycle: int = Field(ge=1, le=10_000, description="flight number of this engine, from 1")
    flight_class: Literal[1, 2, 3] = Field(description="1 short, 2 medium, 3 long")
    t: Readings = Field(description="seconds since take-off")
    alt: Readings
    Mach: Readings
    TRA: Readings
    T2: Readings
    T24: Readings
    T30: Readings
    T48: Readings
    T50: Readings
    P15: Readings
    P2: Readings
    P21: Readings
    P24: Readings
    Ps30: Readings
    P40: Readings
    P50: Readings
    Nf: Readings
    Nc: Readings
    Wf: Readings

    @model_validator(mode="after")
    def readings_are_complete_and_plausible(self) -> "Flight":
        moments = len(self.t)
        for name in ["t", *MEASUREMENTS]:
            values = np.asarray(getattr(self, name), dtype=float)
            if len(values) != moments:
                raise ValueError(f"{name}: {len(values)} values, but t has {moments}")
            if not np.isfinite(values).all():
                raise ValueError(f"{name}: contains NaN or infinity")
            low, high = LIMITS.get(name, (0.0, np.inf))
            outside = (values < low) | (values > high)
            if outside.any():
                first = int(np.argmax(outside))
                raise ValueError(
                    f"{name} = {values[first]} at moment {first} is outside [{low}, {high}]"
                )
        return self


class Engine(BaseModel):
    """One engine and its flights so far (all of them, for trends and its own normal)."""

    model_config = ConfigDict(strict=True, frozen=True)

    file: str = Field(min_length=1, max_length=32, description="fleet or data file, e.g. DS02")
    unit: int = Field(ge=1, description="engine number within the file")
    flights: list[Flight] = Field(min_length=1)

    @model_validator(mode="after")
    def flight_numbers_are_unique(self) -> "Engine":
        cycles = [f.cycle for f in self.flights]
        if len(set(cycles)) != len(cycles):
            raise ValueError("each flight number (cycle) may appear only once")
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
    """Flights left after the newest flight: best guess, an 80% range and a status."""

    model_config = ConfigDict(frozen=True)

    file: str
    unit: int
    cycle: int = Field(description="the newest flight, the one predicted for")
    rul_low: float = Field(ge=0)
    rul_middle: float = Field(ge=0)
    rul_high: float = Field(ge=0)
    status: Status
    message: str
    model_version: str

    @model_validator(mode="after")
    def range_is_ordered(self) -> "EnginePrediction":
        if not self.rul_low <= self.rul_middle <= self.rul_high:
            raise ValueError("expected rul_low <= rul_middle <= rul_high")
        return self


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
