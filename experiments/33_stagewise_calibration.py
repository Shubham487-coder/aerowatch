"""Experiment 33: one calibration margin vs a margin per predicted life stage (training engines).

Same test as experiment 21: for each version v1-v7, its known training engines in 4 rounds by
engine (seed 42); per round the healthy-engine model learns from the learning engines only.
Judges are not used. Final model features (flight table + own baseline + phases).
Two ways to widen low-high, both measured on held-aside learning engines (5 groups by engine):
- one margin for every flight (current)
- one margin per group of the model's own predicted flights left (<=20, 21-40, 41-60, >60)
Rule, fixed in advance: the stage-wise margin is adopted if its coverage is >= 0.75 in every group
of true flights left and its range is narrower near the end (1-20 left) than the current one.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, StratifiedKFold

from aerowatch.features.condition_norm import HealthyEngineModel

spec = importlib.util.spec_from_file_location(
    "diagnosis", Path(__file__).with_name("28_cnn_diagnosis.py")
)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)

OUT_FILE = Path("docs/data/stagewise_calibration.csv")
SEED = 42
N_FOLDS = 4
N_CALIBRATION_FOLDS = 5
TARGET = 0.80
SETTINGS = {"max_leaf_nodes": 31, "min_samples_leaf": 10, "learning_rate": 0.1, "max_iter": 200}
STAGE_EDGES = [-np.inf, 20, 40, 60, np.inf]  # predicted flights left
TRUE_BINS = [0, 10, 20, 40, 60, 200]
TRUE_LABELS = ["1-10 left", "11-20 left", "21-40 left", "41-60 left", "over 60 left"]


def booster(quantile: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, random_state=SEED, **SETTINGS
    )


def three_values(train, test, features) -> np.ndarray:
    values = np.column_stack(
        [
            booster(q).fit(train[features], train["rul"]).predict(test[features])
            for q in (0.1, 0.5, 0.9)
        ]
    )
    return np.sort(values, axis=1)


def margins(learn, features) -> tuple[float, np.ndarray]:
    """Held-aside misses -> one overall margin, and one margin per predicted-life stage."""
    engines = learn["engine"].unique()
    misses, predicted = [], []
    for train_idx, held_idx in KFold(N_CALIBRATION_FOLDS, shuffle=True, random_state=SEED).split(
        engines
    ):
        train = learn[learn["engine"].isin(engines[train_idx])]
        held = learn[learn["engine"].isin(engines[held_idx])]
        low, middle, high = three_values(train, held, features).T
        real = held["rul"].to_numpy()
        misses.append(np.maximum(low - real, real - high))
        predicted.append(middle)
    misses, predicted = np.concatenate(misses), np.concatenate(predicted)
    overall = float(np.quantile(misses, TARGET, method="higher"))
    stage = np.digitize(predicted, STAGE_EDGES[1:-1])
    per_stage = np.array(
        [
            np.quantile(misses[stage == s], TARGET, method="higher")
            if (stage == s).sum() >= 20
            else overall
            for s in range(len(STAGE_EDGES) - 1)
        ]
    )
    return overall, per_stage


def versions_from(engines: pd.DataFrame) -> dict[int, pd.DataFrame]:
    order = engines.groupby("stage")["first_week"].min().sort_values().index.tolist()
    versions = {1: engines[engines["role"] == "initial_training"]}
    for version in range(2, len(order) + 1):
        versions[version] = engines[engines["stage"].isin(order[:version])]
    return versions


def main() -> None:
    moments = pd.read_parquet(d.MOMENTS_FILE, filters=[("split", "==", "dev")])
    engines = moments.groupby("engine", as_index=False).agg(
        file=("file", "first"),
        unit=("unit", "first"),
        stage=("stage", "first"),
        role=("role", "first"),
        first_week=("week", "min"),
    )
    parts = []
    for version, known in versions_from(engines).items():
        known = known.reset_index(drop=True)
        data = moments[moments["engine"].isin(set(known["engine"]))]
        folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for learn_idx, _ in folds.split(known, known["stage"]):
            learn_engines = set(known.loc[learn_idx, "engine"])
            healthy = HealthyEngineModel().fit(data[data["engine"].isin(learn_engines)])
            table = d.flight_table(healthy.residuals(data), known)
            features = [c for c in table.columns if c not in d.NOT_INPUTS]
            learn = table[table["engine"].isin(learn_engines)]
            test = table[~table["engine"].isin(learn_engines) & (table["health_state"] == 0)]
            overall, per_stage = margins(learn, features)
            low, middle, high = three_values(learn, test, features).T
            stage_margin = per_stage[np.digitize(middle, STAGE_EDGES[1:-1])]
            parts.append(
                pd.DataFrame(
                    {
                        "version": version,
                        "rul": test["rul"].to_numpy(),
                        "middle": middle,
                        "one_low": low - overall,
                        "one_high": high + overall,
                        "stage_low": low - stage_margin,
                        "stage_high": high + stage_margin,
                    }
                )
            )
        print(f"version {version} done")

    results = pd.concat(parts, ignore_index=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.round(3).to_csv(OUT_FILE, index=False)
    results["left"] = pd.cut(
        results["rul"], bins=TRUE_BINS, labels=TRUE_LABELS, include_lowest=True
    )

    def describe(frame: pd.DataFrame) -> pd.Series:
        out = {}
        for method in ("one", "stage"):
            low, high = frame[f"{method}_low"], frame[f"{method}_high"]
            out[f"{method}_coverage"] = ((frame["rul"] >= low) & (frame["rul"] <= high)).mean()
            out[f"{method}_width"] = (high - low).mean()
        return pd.Series(out)

    table = results.groupby("left", observed=True).apply(describe)
    print("\ntraining engines, worn flights, versions v1-v7 (one margin vs margin per stage):")
    print(table.round(2))
    print("\nall worn flights:")
    print(describe(results).round(2).to_string())

    near_end = results[results["rul"] <= 20]
    near = describe(near_end)
    adopted = (table["stage_coverage"] >= 0.75).all() and near["stage_width"] < near["one_width"]
    print(
        f"\nnear the end (1-20 left): width {near['one_width']:.1f} -> {near['stage_width']:.1f}; "
        f"stage-wise margin {'adopted' if adopted else 'not adopted'}"
    )


if __name__ == "__main__":
    main()
