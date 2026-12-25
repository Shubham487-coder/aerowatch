"""RUL model (decision 005): how many flights an engine has left, as low / middle / high.

Three gradient-boosting models learn the 10%, 50% and 90% points of the real RUL from the flight
table (build_flight_table) of the engines the current version knows. The low-high range is then
widened so it is right 8 times out of 10 on engines held aside (5 groups by engine, learning
engines only), with one widening per stage of predicted life (under 20, 20-40, 40-60, 60 and
over flights).
A stage with too few held-aside flights uses the overall widening instead.
A middle value above 60 is marked early_wear, shown as "early wear: more than about 60 flights
left". If a widening is negative (the raw range was already too wide), low and high never cross
the middle.
Learned again from scratch for every model version (experiments 31 and 34).
"""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

ENGINE_KEYS = ["file", "unit"]
NOT_INPUTS = {
    "file",
    "unit",
    "engine",
    "health_state",
    "rul",
    "rul_label",
    "week",
    "split",
    "stage",
    "role",
}
QUANTILES = (0.1, 0.5, 0.9)
SETTINGS = {"max_leaf_nodes": 31, "min_samples_leaf": 10, "learning_rate": 0.1, "max_iter": 200}
SEED = 42
CALIBRATION_GROUPS = 5
TARGET_COVERAGE = 0.80
STAGE_EDGES = [20, 40, 60]  # predicted flights left: under 20, 20-40, 40-60, 60 and over
MIN_STAGE_FLIGHTS = 20
EARLY_WEAR = 60


def _booster(quantile: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, random_state=SEED, **SETTINGS
    )


def _fit_three(flights: pd.DataFrame, features: list[str]) -> list[Any]:
    return [_booster(q).fit(flights[features], flights["rul"]) for q in QUANTILES]


def _predict_three(models: list[Any], flights: pd.DataFrame, features: list[str]) -> np.ndarray:
    values = np.column_stack([m.predict(flights[features]) for m in models])
    return np.sort(values, axis=1)  # low <= middle <= high, even if two models cross


def _stage(middle: np.ndarray) -> np.ndarray:
    return np.asarray(np.digitize(middle, STAGE_EDGES))


class RulModel:
    """Learn once per model version from known engines' flights, then predict for any flights."""

    def __init__(self, min_stage_flights: int = MIN_STAGE_FLIGHTS) -> None:
        self.min_stage_flights = min_stage_flights
        self.features: list[str] = []
        self.overall_margin: float = float("nan")
        self.stage_margins: np.ndarray = np.array([])
        self._models: list[Any] = []

    def fit(self, flights: pd.DataFrame) -> "RulModel":
        """Learn from the flight table of finished engines (needs their real rul)."""
        missing = {*ENGINE_KEYS, "rul"} - set(flights.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        engines = flights[ENGINE_KEYS].drop_duplicates()
        if len(engines) < CALIBRATION_GROUPS:
            raise ValueError(f"need at least {CALIBRATION_GROUPS} engines to calibrate the range")

        self.features = [c for c in flights.columns if c not in NOT_INPUTS]
        self._calibrate(flights, engines)
        self._models = _fit_three(flights, self.features)
        return self

    def _calibrate(self, flights: pd.DataFrame, engines: pd.DataFrame) -> None:
        """Misses on engines held aside -> one overall widening and one per predicted stage."""
        engine_of_row = pd.MultiIndex.from_frame(flights[ENGINE_KEYS])
        engine_ids = pd.MultiIndex.from_frame(engines)
        misses, middles = [], []
        groups = KFold(CALIBRATION_GROUPS, shuffle=True, random_state=SEED)
        for _, held_idx in groups.split(engine_ids):
            in_held = engine_of_row.isin(engine_ids[held_idx])
            train, held = flights[~in_held], flights[in_held]
            low, middle, high = _predict_three(
                _fit_three(train, self.features), held, self.features
            ).T
            real = held["rul"].to_numpy()
            misses.append(np.maximum(low - real, real - high))
            middles.append(middle)
        miss, stage = np.concatenate(misses), _stage(np.concatenate(middles))

        self.overall_margin = float(np.quantile(miss, TARGET_COVERAGE, method="higher"))
        self.stage_margins = np.array(
            [
                np.quantile(miss[stage == s], TARGET_COVERAGE, method="higher")
                if (stage == s).sum() >= self.min_stage_flights
                else self.overall_margin
                for s in range(len(STAGE_EDGES) + 1)
            ]
        )

    def predict(self, flights: pd.DataFrame) -> pd.DataFrame:
        """low, middle, high and early_wear for each flight (same rows, same order)."""
        if not self._models:
            raise RuntimeError("fit the model before asking for predictions")
        missing = set(self.features) - set(flights.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        low, middle, high = _predict_three(self._models, flights, self.features).T
        margin = self.stage_margins[_stage(middle)]
        return pd.DataFrame(
            {
                "low": np.minimum(low - margin, middle),
                "middle": middle,
                "high": np.maximum(high + margin, middle),
                "early_wear": middle > EARLY_WEAR,
            },
            index=flights.index,
        )

    def save(self, path: str | Path) -> None:
        """Store the taught model in one file, kept with its model version."""
        if not self._models:
            raise RuntimeError("fit the model before saving it")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "RulModel":
        """Unpack a model stored with `save`. Only load files this project wrote itself."""
        model = joblib.load(Path(path))
        if not isinstance(model, cls):
            raise TypeError("this file does not hold a RulModel")
        return model
