"""Experiment 19: choose the RUL model recipe at every version, as a fresh start on the data
available then. Gradient boosting giving 3 values (low 0.1, middle 0.5, high 0.9).

For each version v1-v7, its known training engines are split into 4 groups by engine (every
stage in every group, seed 42). Per round, the healthy-engine model and the 3 values learn on the
learning engines; the unseen engines are scored. Judges are not used: experiment 20 grades the
chosen recipes on them, version by version.

Rule per version, fixed in advance: coverage (share of real RUL between low and high) >= 0.78
on all flights and on worn flights; among those, the narrowest range on worn flights wins.
For comparison, the best single fixed recipe across all versions is also shown (mean coverage
>= 0.78 and no version below 0.70, then the narrowest mean range on worn flights).
Target: the real RUL (decision 004). Logged to the MLflow experiment rul-model.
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
OUT_FILE = Path("docs/data/final_model_cv.csv")
OUT_BY_VERSION = Path("docs/data/final_model_cv_by_version.csv")
TRACKING_URI = "http://localhost:5000"
EXPERIMENT = "rul-model"
SEED = 42
N_FOLDS = 4
MIN_COVERAGE = 0.78
MIN_VERSION_COVERAGE = 0.70
NOT_INPUTS = ["file", "unit", "engine", "health_state", "rul", "rul_label"]
QUANTILES = [0.1, 0.5, 0.9]
SETTINGS = [
    {"max_leaf_nodes": leaves, "min_samples_leaf": per_leaf, "learning_rate": rate}
    for leaves in (15, 31)
    for per_leaf in (10, 50)
    for rate in (0.05, 0.1)
]


def rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(errors**2)))


def booster(quantile: float, settings: dict) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, max_iter=500, random_state=SEED, **settings
    )


def versions_from(engines: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Version 1 knows the 8 initial engines; each next version adds the next training stage."""
    order = engines.groupby("stage")["first_week"].min().sort_values().index.tolist()
    versions = {1: engines[engines["role"] == "initial_training"]}
    for version in range(2, len(order) + 1):
        versions[version] = engines[engines["stage"].isin(order[:version])]
    if len(versions[1]) != 8 or len(versions[len(order)]) != 60:
        raise ValueError("expected 8 engines in version 1 and 60 in the last version")
    return versions


def version_rounds(moments: pd.DataFrame, versions: dict) -> list:
    """For every version: 4 rounds of (learning table, unseen table), using only that version's
    known engines. Built once."""
    rounds = []
    for version, known in versions.items():
        known = known.reset_index(drop=True)
        data = moments[moments["engine"].isin(set(known["engine"]))]
        folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for learn_idx, _ in folds.split(known, known["stage"]):
            learn_engines = set(known.loc[learn_idx, "engine"])
            healthy = HealthyEngineModel().fit(data[data["engine"].isin(learn_engines)])
            table = build_flight_table(data, healthy).merge(
                known[["file", "unit", "engine"]], on=["file", "unit"]
            )
            is_learn = table["engine"].isin(learn_engines)
            rounds.append((version, table[is_learn], table[~is_learn]))
        print(f"version {version}: {len(known)} engines, {N_FOLDS} rounds built")
    return rounds


def evaluate(settings: dict, rounds: list, features: list[str]) -> pd.DataFrame:
    """Train low, middle and high in every round; one row of mean scores per version."""
    scores = []
    for version, learn, test in rounds:
        values = np.column_stack(
            [
                booster(q, settings).fit(learn[features], learn["rul"]).predict(test[features])
                for q in QUANTILES
            ]
        )
        low, middle, high = np.sort(values, axis=1).T
        real = test["rul"].to_numpy()
        worn = (test["health_state"] == 0).to_numpy()
        inside = (real >= low) & (real <= high)
        scores.append(
            {
                "version": version,
                "rmse_all": rmse(middle - real),
                "rmse_worn": rmse((middle - real)[worn]),
                "coverage_all": inside.mean(),
                "coverage_worn": inside[worn].mean(),
                "width_worn": (high - low)[worn].mean(),
                "crossed_share": float(np.mean(np.any(np.diff(values, axis=1) < 0, axis=1))),
            }
        )
    return pd.DataFrame(scores).groupby("version").mean()


def main() -> None:
    moments = pd.read_parquet(MOMENTS_FILE, filters=[("split", "==", "dev")])
    engines = moments.groupby("engine", as_index=False).agg(
        file=("file", "first"),
        unit=("unit", "first"),
        stage=("stage", "first"),
        role=("role", "first"),
        first_week=("week", "min"),
    )
    versions = versions_from(engines)
    rounds = version_rounds(moments, versions)
    features = [c for c in rounds[0][1].columns if c not in NOT_INPUTS]

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    rows, by_version = [], []
    for number, settings in enumerate(SETTINGS, start=1):
        per_version = evaluate(settings, rounds, features)
        by_version.append(per_version.reset_index().assign(setting=number, **settings))
        result = {
            **settings,
            **per_version.mean().drop("version", errors="ignore").to_dict(),
            "worst_version_coverage": per_version[["coverage_all", "coverage_worn"]].min().min(),
        }
        rows.append(result)
        with mlflow.start_run(run_name=f"setting {number:02d}"):
            mlflow.log_params(
                {
                    **settings,
                    "quantiles": "0.1/0.5/0.9",
                    "target": "rul",
                    "test": "per version, 4 rounds",
                    "seed": SEED,
                    "judges_used": False,
                }
            )
            mlflow.log_metrics({k: v for k, v in result.items() if k not in settings})
            for version, row in per_version.iterrows():
                for metric in ("rmse_worn", "coverage_worn", "width_worn"):
                    mlflow.log_metric(f"{metric}_by_version", row[metric], step=int(version))
        print(f"setting {number}/{len(SETTINGS)} done")

    # 1. all settings, averaged over the 7 versions
    table = pd.DataFrame(rows)
    table.insert(0, "setting", range(1, len(SETTINGS) + 1))
    table["passes"] = (
        (table["coverage_all"] >= MIN_COVERAGE)
        & (table["coverage_worn"] >= MIN_COVERAGE)
        & (table["worst_version_coverage"] >= MIN_VERSION_COVERAGE)
    )
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(OUT_FILE, index=False)
    print(
        "\n1. all settings (averaged over the 7 versions), narrowest range on worn flights first:"
    )
    print(table.sort_values("width_worn").round(3).to_string(index=False))

    # 2. the best single fixed recipe, for comparison
    allowed = table[table["passes"]]
    if allowed.empty:
        print("\n2. no single fixed recipe passes the coverage rule")
    else:
        print("\n2. best single fixed recipe (for comparison):")
        print(allowed.loc[allowed["width_worn"].idxmin()].round(3).to_string())

    # 3. the fresh-start choice: each version picks its own recipe
    long = pd.concat(by_version, ignore_index=True)
    long.round(3).to_csv(OUT_BY_VERSION, index=False)
    honest = long[(long["coverage_all"] >= MIN_COVERAGE) & (long["coverage_worn"] >= MIN_COVERAGE)]
    best = honest.loc[honest.groupby("version")["width_worn"].idxmin()]
    print("\n3. recipe each version picks for itself (coverage >= 0.78, then narrowest range):")
    print(
        best[
            [
                "version",
                "setting",
                "max_leaf_nodes",
                "min_samples_leaf",
                "learning_rate",
                "rmse_worn",
                "coverage_worn",
                "width_worn",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    missing = sorted(set(versions) - set(best["version"]))
    if missing:
        print(
            f"versions where no recipe reaches coverage {MIN_COVERAGE}: {missing} "
            "(their range needs widening)"
        )


if __name__ == "__main__":
    main()
