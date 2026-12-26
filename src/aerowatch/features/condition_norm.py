"""Healthy-engine model (decision 003): what a healthy engine's sensors should read.

It learns from the healthy flights (health_state = 1) of the engines the current model version
knows, and gives residuals = actual sensor value − expected healthy value. Residuals show wear.
Use the loader's every-10th-second data (keep_every=10).
"""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

CONDITIONS = ["alt", "Mach", "TRA", "T2"]
SENSORS = [
    "T24",
    "T30",
    "T48",
    "T50",
    "P15",
    "P2",
    "P21",
    "P24",
    "Ps30",
    "P40",
    "P50",
    "Nf",
    "Nc",
    "Wf",
]


class HealthyEngineModel:
    """Learn once from known engines' healthy flights, then give residuals for any flights."""

    def __init__(self) -> None:
        self._model: Any = None

    def fit(self, seconds: pd.DataFrame) -> "HealthyEngineModel":
        """Learn from the healthy flights in `seconds` (worn flights are ignored)."""
        missing = set(CONDITIONS + SENSORS + ["health_state"]) - set(seconds.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        healthy = seconds[seconds["health_state"] == 1]
        if healthy.empty:
            raise ValueError("no healthy flights to learn from")
        self._model = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2),
            StandardScaler(),
            Ridge(alpha=1.0, solver="svd"),
        ).fit(healthy[CONDITIONS].astype("float64"), healthy[SENSORS].astype("float64"))
        return self

    def residuals(self, seconds: pd.DataFrame) -> pd.DataFrame:
        """Same table, with each sensor replaced by actual − expected healthy value."""
        if self._model is None:
            raise RuntimeError("fit the model before asking for residuals")
        missing = set(CONDITIONS + SENSORS) - set(seconds.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        # Worked out in 64-bit, stored in 32-bit like the data (data/load.py). In 32-bit the result
        # changed in the last digit with how many rows were computed together (the whole fleet in
        # an experiment, one engine in an API request), which flipped a few tree splits. Now the
        # same moment always gives the same residual, however it is batched or sent.
        conditions = seconds[CONDITIONS].astype("float32")
        expected = self._model.predict(conditions.astype("float64"))
        actual = seconds[SENSORS].to_numpy(dtype="float32").astype("float64")
        result = seconds.copy()
        result[CONDITIONS] = conditions
        result[SENSORS] = (actual - expected).astype("float32")
        return result

    def save(self, path: str | Path) -> None:
        """Store the taught model in one file, kept with its model version."""
        if self._model is None:
            raise RuntimeError("fit the model before saving it")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path: str | Path) -> "HealthyEngineModel":
        """Unpack a model stored with `save`. Only load files this project wrote itself."""
        box = cls()
        box._model = joblib.load(Path(path))
        return box
