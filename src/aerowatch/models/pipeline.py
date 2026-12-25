"""The served model: flight moments in, low / middle / high and early_wear per flight out.

One package for the model registry (MLflow pyfunc) that holds both taught pieces of a model
version: the healthy-engine model (residuals) and the RUL model. Input: every-10th-second moments
of an engine's flights so far, in any order; earlier flights are needed for trends and the own
baseline. health_state and rul are not needed (unknown while an engine is flying).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from mlflow.pyfunc.model import PythonModel

from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import HealthyEngineModel
from aerowatch.models.rul import RulModel

ANSWERS = ["health_state", "rul"]  # only known after an engine has finished
OUTPUT = ["file", "unit", "cycle", "low", "middle", "high", "early_wear"]


def predict_flights(
    seconds: pd.DataFrame, healthy: HealthyEngineModel, rul: RulModel
) -> pd.DataFrame:
    """One row per flight: file, unit, cycle, low, middle, high, early_wear."""
    seconds = seconds.assign(**{c: np.nan for c in ANSWERS if c not in seconds.columns})
    table = build_flight_table(seconds, healthy, with_label=False)
    return pd.concat([table[["file", "unit", "cycle"]], rul.predict(table)], axis=1)[OUTPUT]


class RulPipeline(PythonModel):
    """MLflow wrapper: loads the two taught pieces stored with the model, then predicts."""

    def load_context(self, context: Any) -> None:
        self.healthy = HealthyEngineModel.load(Path(context.artifacts["healthy"]))
        self.rul = RulModel.load(Path(context.artifacts["rul"]))

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> pd.DataFrame:
        return predict_flights(model_input, self.healthy, self.rul)
