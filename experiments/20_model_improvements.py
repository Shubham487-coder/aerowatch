"""Experiment 20: which research ideas make the RUL model better? All with honest ranges.

Same test as experiment 19: for each version v1-v7, its known training engines in 4 rounds by
engine (seed 42); per round the healthy-engine model learns from the learning engines only.
Judges are not used.

Variants: base; + own baseline (each sensor's flight residual minus the engine's own average
over its first 10 flights); + phases (residual means in climb, cruise, descent); + both;
+ both + ensemble (3 models on random 80% of the engines, averaged).
Calibration (conformalized quantile regression): inside the learning engines, 3 rounds by
engine measure how far the low-high range misses; the final range is widened by the amount
that catches 80%. Rule, fixed in advance: coverage >= 0.78 (all and worn flights), no version
below 0.70; among those, the narrowest range on worn flights wins.
"""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, StratifiedKFold

from aerowatch.features.aggregate import summarise_flights
from aerowatch.features.condition_norm import SENSORS, HealthyEngineModel
from aerowatch.features.trends import add_trends

MOMENTS_FILE = Path("data/processed/moments.parquet")
OUT_FILE = Path("docs/data/model_improvements.csv")
OUT_BY_VERSION = Path("docs/data/model_improvements_by_version.csv")
TRACKING_URI = "http://localhost:5000"
EXPERIMENT = "rul-model"
SEED = 42
N_FOLDS = 4
N_CALIBRATION_FOLDS = 3
TARGET_COVERAGE = 0.80
MIN_COVERAGE = 0.78
MIN_VERSION_COVERAGE = 0.70
END_OF_LIFE = 40  # "40 or fewer flights left"
BASELINE_FLIGHTS = 10
CRUISE_SHARE = 0.9  # cruise = within 10% of the flight's highest altitude
KEYS = ["file", "unit", "cycle"]
SETTINGS = {"max_leaf_nodes": 31, "min_samples_leaf": 10, "learning_rate": 0.1, "max_iter": 200}
OWN = [f"{s}_vs_own" for s in SENSORS]
PHASES = [f"{s}_{p}" for s in SENSORS for p in ("climb", "cruise", "descent")]
NOT_INPUTS = ["file", "unit", "engine", "health_state", "rul", "rul_label", *OWN, *PHASES]
VARIANTS = {  # name: (own baseline, phases, models in the ensemble)
    "base": (False, False, 1),
    "own_baseline": (True, False, 1),
    "phases": (False, True, 1),
    "own_baseline+phases": (True, True, 1),
    "own_baseline+phases+ensemble": (True, True, 3),
}


def rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")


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
    """Each sensor's flight residual minus the engine's own average over its first 10 flights
    (over the flights so far before flight 10). Looks back only; no health label needed."""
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


def booster(quantile: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, random_state=SEED, **SETTINGS
    )


def fit_predict(train, test, features, members, quantiles=(0.1, 0.5, 0.9)) -> np.ndarray:
    """Columns = the quantiles, averaged over `members` models (each on a random 80% of the
    training engines when members > 1), sorted so they never cross."""
    rng = np.random.default_rng(SEED)
    engines = train["engine"].unique()
    predictions = []
    for _ in range(members):
        part = train
        if members > 1:
            chosen = rng.choice(engines, size=int(0.8 * len(engines)), replace=False)
            part = train[train["engine"].isin(chosen)]
        predictions.append(
            np.column_stack(
                [
                    booster(q).fit(part[features], part["rul"]).predict(test[features])
                    for q in quantiles
                ]
            )
        )
    return np.sort(np.mean(predictions, axis=0), axis=1)


def widening(learn, features, members) -> float:
    """How much to widen low-high so that it catches 80% on engines held aside (learning only)."""
    engines = learn["engine"].unique()
    misses = []
    folds = KFold(n_splits=N_CALIBRATION_FOLDS, shuffle=True, random_state=SEED)
    for train_idx, held_idx in folds.split(engines):
        train = learn[learn["engine"].isin(engines[train_idx])]
        held = learn[learn["engine"].isin(engines[held_idx])]
        low, high = fit_predict(train, held, features, members, quantiles=(0.1, 0.9)).T
        real = held["rul"].to_numpy()
        misses.append(np.maximum(low - real, real - high))
    return float(np.quantile(np.concatenate(misses), TARGET_COVERAGE, method="higher"))


def score_round(learn, test, features, members) -> dict:
    extra = widening(learn, features, members)
    low, middle, high = fit_predict(learn, test, features, members).T
    real = test["rul"].to_numpy()
    worn = (test["health_state"] == 0).to_numpy()
    end = real <= END_OF_LIFE
    raw_inside = (real >= low) & (real <= high)
    low, high = low - extra, high + extra
    inside = (real >= low) & (real <= high)
    width = high - low
    return {
        "rmse_all": rmse(middle - real),
        "rmse_worn": rmse((middle - real)[worn]),
        "rmse_end": rmse((middle - real)[end]),
        "coverage_before": raw_inside.mean(),
        "coverage_all": inside.mean(),
        "coverage_worn": inside[worn].mean(),
        "width_worn": width[worn].mean(),
        "width_end": width[end].mean(),
        "widened_by": extra,
    }


def versions_from(engines: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Version 1 knows the 8 initial engines; each next version adds the next training stage."""
    order = engines.groupby("stage")["first_week"].min().sort_values().index.tolist()
    versions = {1: engines[engines["role"] == "initial_training"]}
    for version in range(2, len(order) + 1):
        versions[version] = engines[engines["stage"].isin(order[:version])]
    return versions


def main() -> None:
    moments = pd.read_parquet(MOMENTS_FILE, filters=[("split", "==", "dev")])
    engines = moments.groupby("engine", as_index=False).agg(
        file=("file", "first"),
        unit=("unit", "first"),
        stage=("stage", "first"),
        role=("role", "first"),
        first_week=("week", "min"),
    )
    rounds = []
    for version, known in versions_from(engines).items():
        known = known.reset_index(drop=True)
        data = moments[moments["engine"].isin(set(known["engine"]))]
        folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for learn_idx, _ in folds.split(known, known["stage"]):
            learn_engines = set(known.loc[learn_idx, "engine"])
            healthy = HealthyEngineModel().fit(data[data["engine"].isin(learn_engines)])
            table = build_table(data, healthy, known)
            is_learn = table["engine"].isin(learn_engines)
            rounds.append((version, table[is_learn], table[~is_learn]))
        print(f"version {version}: {len(known)} engines, {N_FOLDS} rounds built")
    base_features = [c for c in rounds[0][1].columns if c not in NOT_INPUTS]

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    rows, by_version = [], []
    for name, (own, phases, members) in VARIANTS.items():
        features = base_features + (OWN if own else []) + (PHASES if phases else [])
        scores = [
            {"version": v, **score_round(learn, test, features, members)}
            for v, learn, test in rounds
        ]
        per_version = pd.DataFrame(scores).groupby("version").mean()
        by_version.append(per_version.reset_index().assign(variant=name))
        result = {
            "variant": name,
            **per_version.mean().to_dict(),
            "worst_version_coverage": per_version[["coverage_all", "coverage_worn"]].min().min(),
        }
        rows.append(result)
        with mlflow.start_run(run_name=f"improvement: {name}"):
            mlflow.log_params(
                {
                    **SETTINGS,
                    "variant": name,
                    "own_baseline": own,
                    "phases": phases,
                    "ensemble_members": members,
                    "calibrated": True,
                    "target": "rul",
                    "judges_used": False,
                }
            )
            mlflow.log_metrics({k: v for k, v in result.items() if k != "variant"})
            for version, row in per_version.iterrows():
                for metric in ("rmse_worn", "coverage_worn", "width_worn"):
                    mlflow.log_metric(f"{metric}_by_version", row[metric], step=int(version))
        print(f"variant {name} done")

    table = pd.DataFrame(rows)
    table["passes"] = (
        (table["coverage_all"] >= MIN_COVERAGE)
        & (table["coverage_worn"] >= MIN_COVERAGE)
        & (table["worst_version_coverage"] >= MIN_VERSION_COVERAGE)
    )
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(OUT_FILE, index=False)
    pd.concat(by_version, ignore_index=True).round(3).to_csv(OUT_BY_VERSION, index=False)

    print("\nall variants (averaged over the 7 versions):")
    print(table.round(3).to_string(index=False))
    allowed = table[table["passes"]]
    if allowed.empty:
        print("\nno variant passes the coverage rule")
    else:
        print("\nchosen (coverage rule, then narrowest honest range on worn flights):")
        print(allowed.loc[allowed["width_worn"].idxmin()].round(3).to_string())


if __name__ == "__main__":
    main()
