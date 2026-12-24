"""Experiment 23: where does the RUL model's error come from? (looks only, changes nothing)

Current best model (decision 005): gradient boosting, middle value, flight table + own baseline +
phases. Version 7 (all 60 training engines), the same 4 rounds by engine (seed 42): every engine
is predicted once by a model that did not learn from it. Judges are not used.
Error tables by kind of wear, flight type and life stage, plus the worst engines.
bias = mean(predicted − real): positive means too many flights predicted (too late, dangerous).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

from aerowatch.features.aggregate import summarise_flights
from aerowatch.features.condition_norm import SENSORS, HealthyEngineModel
from aerowatch.features.trends import add_trends

MOMENTS_FILE = Path("data/processed/moments.parquet")
SCHEDULE_FILE = Path("data/schedule.csv")
OUT_FILE = Path("docs/data/error_analysis_predictions.csv")
SEED = 42
N_FOLDS = 4
BASELINE_FLIGHTS = 10
CRUISE_SHARE = 0.9
KEYS = ["file", "unit", "cycle"]
BOOST = {"max_leaf_nodes": 31, "min_samples_leaf": 10, "learning_rate": 0.1, "max_iter": 200}
NOT_INPUTS = ["file", "unit", "engine", "health_state", "rul", "rul_label"]


def phase_means(residuals: pd.DataFrame) -> pd.DataFrame:
    """Per flight: mean of each sensor residual in climb, cruise and descent."""
    flight = [residuals[k] for k in KEYS]
    peak = residuals.groupby(KEYS)["alt"].transform("max")
    cruise = residuals["alt"] >= CRUISE_SHARE * peak
    cruise_t = residuals["t"].where(cruise)
    first, last = (
        cruise_t.groupby(flight).transform("min"),
        cruise_t.groupby(flight).transform("max"),
    )
    phase = np.select(
        [cruise, residuals["t"] < first, residuals["t"] > last],
        ["cruise", "climb", "descent"],
        default="cruise",
    )
    means = residuals.assign(phase=phase).groupby([*KEYS, "phase"])[SENSORS].mean().unstack("phase")
    means.columns = [f"{s}_{p}" for s, p in means.columns]
    return means.reset_index()


def add_own_baseline(table: pd.DataFrame) -> pd.DataFrame:
    """Each sensor's flight residual minus the engine's own average over its first 10 flights."""
    table = table.sort_values(KEYS).reset_index(drop=True)
    engine = [table["file"], table["unit"]]
    early = table["cycle"] <= BASELINE_FLIGHTS
    for sensor in SENSORS:
        running = table.groupby(["file", "unit"])[f"{sensor}_mean"].transform(
            lambda v: v.expanding().mean()
        )
        baseline = running.where(early).groupby(engine).ffill()
        table[f"{sensor}_vs_own"] = table[f"{sensor}_mean"] - baseline
    return table


def build_table(
    data: pd.DataFrame, healthy: HealthyEngineModel, known: pd.DataFrame
) -> pd.DataFrame:
    residuals = healthy.residuals(data)
    table = add_trends(summarise_flights(residuals)).merge(phase_means(residuals), on=KEYS)
    table = add_own_baseline(table)
    return table.merge(known[["file", "unit", "engine"]], on=["file", "unit"])


def life_stage(row: pd.Series) -> str:
    if row["health_state"] == 1:
        return "1 healthy"
    if row["rul"] > 40:
        return "2 worn, >40 left"
    if row["rul"] > 20:
        return "3 worn, 21-40 left"
    return "4 worn, <=20 left"


def error_table(predictions: pd.DataFrame, by: str) -> pd.DataFrame:
    grouped = predictions.groupby(by)
    return pd.DataFrame(
        {
            "engines": grouped["engine"].nunique(),
            "flights": grouped.size(),
            "rmse": grouped["error"].apply(lambda e: np.sqrt(np.mean(e**2))),
            "bias": grouped["error"].mean(),
        }
    ).round(2)


def main() -> None:
    moments = pd.read_parquet(MOMENTS_FILE, filters=[("split", "==", "dev")])
    known = moments.groupby("engine", as_index=False)[["file", "unit", "stage"]].first()
    facts = (
        pd.read_csv(SCHEDULE_FILE)
        .groupby("engine", as_index=False)
        .agg(
            failure_type=("failure_type", "first"),
            flight_class=("flight_class", "first"),
            life=("cycle", "max"),
        )
    )

    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    parts = []
    for fold, (learn_idx, _) in enumerate(folds.split(known, known["stage"]), start=1):
        learn_engines = set(known.loc[learn_idx, "engine"])
        healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(learn_engines)])
        table = build_table(moments, healthy, known)
        learn = table[table["engine"].isin(learn_engines)]
        test = table[~table["engine"].isin(learn_engines)].copy()
        features = [c for c in table.columns if c not in NOT_INPUTS]
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.5, random_state=SEED, **BOOST
        ).fit(learn[features], learn["rul"])
        test["predicted"] = model.predict(test[features])
        parts.append(test[["engine", "cycle", "health_state", "rul", "predicted"]])
        print(f"round {fold} done")

    predictions = (
        pd.concat(parts, ignore_index=True)
        .merge(facts.drop(columns="flight_class"), on="engine")
        .merge(facts[["engine", "flight_class"]], on="engine")
    )
    predictions["error"] = predictions["predicted"] - predictions["rul"]
    predictions["life_stage"] = predictions.apply(life_stage, axis=1)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    predictions.round(3).to_csv(OUT_FILE, index=False)

    worn = predictions[predictions["health_state"] == 0]
    print("\n1. worn flights, by kind of wear:")
    print(error_table(worn, "failure_type").sort_values("rmse", ascending=False))
    print("\n2. worn flights, by flight type (1 short, 2 medium, 3 long):")
    print(error_table(worn, "flight_class"))
    print("\n3. all flights, by life stage:")
    print(error_table(predictions, "life_stage"))
    print("\n4. the 10 worst engines (worn flights):")
    per_engine = (
        worn.groupby("engine")
        .agg(
            failure_type=("failure_type", "first"),
            flight_class=("flight_class", "first"),
            life=("life", "first"),
            rmse=("error", lambda e: np.sqrt(np.mean(e**2))),
            bias=("error", "mean"),
        )
        .round(2)
    )
    print(per_engine.sort_values("rmse", ascending=False).head(10).to_string())
    print(
        f"\noverall: worn-flight RMSE {np.sqrt(np.mean(worn['error'] ** 2)):.2f}, "
        f"bias {worn['error'].mean():.2f}"
    )


if __name__ == "__main__":
    main()
