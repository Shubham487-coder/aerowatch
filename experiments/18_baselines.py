"""Experiment 18: simple baselines and the label check (Phase 3, step 2), logged to MLflow.

The 60 training engines are split into 5 groups by engine (every stage in every group, seed 42).
Each round, the healthy-engine model learns from the 48 learning engines only, the flight table is
built, every contestant learns on the 48 and predicts the 12 unseen engines. Judges are not used.

Contestants:
- calendar: average life of the learning engines minus flights flown (no sensors)
- per_cycle: average real RUL of learning engines at the same flight number (no sensors)
- boosting_raw / boosting_label: gradient boosting on the flight table, aiming at the real RUL or
  at the piece-wise label
Scores, always against the real RUL: RMSE on all flights and on worn flights (in flights).
"""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import HealthyEngineModel

MOMENTS_FILE = Path("data/processed/moments.parquet")
OUT_FILE = Path("docs/data/baselines.csv")
TRACKING_URI = "http://localhost:5000"
EXPERIMENT = "rul-baselines"
SEED = 42
N_FOLDS = 5
NOT_INPUTS = ["file", "unit", "engine", "health_state", "rul", "rul_label"]


def rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(errors**2)))


def score(test: pd.DataFrame, prediction: np.ndarray) -> dict[str, float]:
    """Errors against the real RUL, on all flights and on worn flights only."""
    errors = prediction - test["rul"].to_numpy()
    worn = (test["health_state"] == 0).to_numpy()
    return {"rmse_all": rmse(errors), "rmse_worn": rmse(errors[worn])}


def predict_all(learn: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Every contestant learns on `learn` and predicts `test`."""
    average_life = learn.groupby("engine")["cycle"].max().mean()
    per_cycle = learn.groupby("cycle")["rul"].mean()
    features = [c for c in learn.columns if c not in NOT_INPUTS]

    predictions = {
        "calendar": np.clip(average_life - test["cycle"].to_numpy(), 0, None),
        "per_cycle": test["cycle"].map(per_cycle).fillna(0).to_numpy(),
    }
    for name, target in (("boosting_raw", "rul"), ("boosting_label", "rul_label")):
        model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=SEED)
        model.fit(learn[features], learn[target])
        predictions[name] = model.predict(test[features])
    return predictions


def main() -> None:
    moments = pd.read_parquet(MOMENTS_FILE, filters=[("split", "==", "dev")])
    engines = moments.groupby("engine", as_index=False)[["file", "unit", "stage"]].first()
    print(f"{len(engines)} training engines, {len(moments)} moments")

    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for fold, (learn_idx, test_idx) in enumerate(folds.split(engines, engines["stage"]), start=1):
        learn_engines = set(engines.loc[learn_idx, "engine"])
        healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(learn_engines)])
        table = build_flight_table(moments, healthy).merge(
            engines[["file", "unit", "engine"]], on=["file", "unit"]
        )
        learn = table[table["engine"].isin(learn_engines)]
        test = table[~table["engine"].isin(learn_engines)]
        for name, prediction in predict_all(learn, test).items():
            rows.append({"fold": fold, "contestant": name, **score(test, prediction)})
        print(
            f"round {fold} done: {len(learn_engines)} learning, {test['engine'].nunique()} unseen"
        )

    results = pd.DataFrame(rows)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.round(3).to_csv(OUT_FILE, index=False)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    for name, part in results.groupby("contestant", sort=False):
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "contestant": name,
                    "folds": N_FOLDS,
                    "seed": SEED,
                    "engines": len(engines),
                    "judges_used": False,
                }
            )
            for _, row in part.iterrows():
                mlflow.log_metric("rmse_all", row["rmse_all"], step=int(row["fold"]))
                mlflow.log_metric("rmse_worn", row["rmse_worn"], step=int(row["fold"]))
            mlflow.log_metric("rmse_all_mean", part["rmse_all"].mean())
            mlflow.log_metric("rmse_worn_mean", part["rmse_worn"].mean())

    print("\nmean over the 5 rounds (in flights, against the real RUL):")
    print(
        results.groupby("contestant", sort=False)[["rmse_all", "rmse_worn"]]
        .agg(["mean", "min", "max"])
        .round(2)
    )


if __name__ == "__main__":
    main()
