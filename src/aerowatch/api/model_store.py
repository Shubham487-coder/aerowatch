"""Loading the served model from the MLflow registry, and turning its output into answers.

The API holds no model files: it loads <model_name>@<alias> (e.g. aerowatch-rul@champion) at
startup and again on /admin/reload, so a promotion in MLflow reaches the API without a rebuild.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd

from aerowatch.api.schemas import Answer, EnginePrediction, PredictRequest, Status
from aerowatch.api.settings import Settings
from aerowatch.models.rul import EARLY_WEAR

Predictor = Callable[[pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class LoadedModel:
    """A model version ready to answer: flight moments in, one row per flight out."""

    predict: Predictor
    version: str
    loaded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


Loader = Callable[[Settings], LoadedModel]


def load_from_registry(settings: Settings) -> LoadedModel:
    """Load <model_name>@<model_alias>; fails with a clear message if it does not exist."""
    import mlflow.pyfunc
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    try:
        found = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    except Exception as error:  # the MLflow client raises several kinds
        raise RuntimeError(
            f"cannot find {settings.model_name}@{settings.model_alias} at "
            f"{settings.mlflow_tracking_uri}: start MLflow and run `make train` first"
        ) from error
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model = mlflow.pyfunc.load_model(f"models:/{settings.model_name}/{found.version}")
    return LoadedModel(predict=model.predict, version=str(found.version))


def to_moments(request: PredictRequest) -> pd.DataFrame:
    """The request as the model's input table: one row per moment of every flight."""
    tables = []
    for engine in request.engines:
        for flight in engine.flights:
            columns = flight.model_dump(exclude={"cycle", "flight_class"})
            tables.append(
                pd.DataFrame(columns).assign(
                    file=engine.file,
                    unit=engine.unit,
                    cycle=flight.cycle,
                    flight_class=flight.flight_class,
                )
            )
    return pd.concat(tables, ignore_index=True)


def status_of(middle: float, early_wear: bool, settings: Settings) -> tuple[Status, str]:
    if early_wear:
        return "EARLY_WEAR", f"early wear: more than about {EARLY_WEAR} flights left"
    if middle < settings.critical_below:
        return "CRITICAL", f"about {middle:.0f} flights left: plan removal now"
    if middle < settings.warning_below:
        return "WARNING", f"about {middle:.0f} flights left: plan removal soon"
    return "MONITOR", f"about {middle:.0f} flights left"


def predict_engines(
    request: PredictRequest, model: LoadedModel, settings: Settings, answer: Answer = "newest"
) -> list[EnginePrediction]:
    """Answers in the order the engines were sent: each engine's newest flight, or every flight.

    Every answer uses only that flight and the earlier ones, so answering all flights at once
    gives the same numbers as asking after each flight in turn.
    """
    flights = model.predict(to_moments(request)).sort_values("cycle")
    if answer == "newest":
        flights = flights.groupby(["file", "unit"]).tail(1)
    by_engine = dict(list(flights.groupby(["file", "unit"])))
    answers = []
    for engine in request.engines:
        for row in by_engine[(engine.file, engine.unit)].itertuples(index=False):
            low, middle, high = (
                max(0.0, round(float(v), 1)) for v in (row.low, row.middle, row.high)
            )
            status, message = status_of(middle, bool(row.early_wear), settings)
            answers.append(
                EnginePrediction(
                    file=engine.file,
                    unit=engine.unit,
                    cycle=int(row.cycle),
                    rul_low=low,
                    rul_middle=middle,
                    rul_high=high,
                    status=status,
                    message=message,
                    model_version=model.version,
                )
            )
    return answers
