"""Experiment 31: the final RUL model run week by week through the calendar, as the real system will.

Frozen design (decision 005): gradient boosting, flight table + own baseline + phases, low/middle/high,
range calibrated with 5 groups by engine, relearned at every version. No smoothing (experiment 27),
no CNN (experiments 22-29).
Versions are promoted in the weeks found by the Phase 1 replay. Each version learns from the training
engines finished by then (own healthy-engine model, own calibration). Every calendar flight is predicted
by the version in use in its week, from the engine's past only. Flights of engines the predicting
version learned from are not scored.
This is the one-time judge test. Pass lines fixed before running: coverage on judges (worn) >= 0.78;
accuracy goal per stage: real-time error at most 20% above the full model (all 60 training engines).
"""

import importlib.util
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from aerowatch.features.condition_norm import HealthyEngineModel

spec = importlib.util.spec_from_file_location(
    "diagnosis", Path(__file__).with_name("28_cnn_diagnosis.py")
)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)

MOMENTS_FILE = Path("data/processed/moments.parquet")
SCHEDULE_FILE = Path("data/schedule.csv")
OUT_FILE = Path("docs/data/final_realtime_predictions.csv")
TRACKING_URI = "http://localhost:5000"
SEED = 42
PROMOTION_WEEK = {1: 0, 2: 30, 3: 45, 4: 59, 5: 73, 6: 87, 7: 101}  # from the Phase 1 replay
SETTINGS = {"max_leaf_nodes": 31, "min_samples_leaf": 10, "learning_rate": 0.1, "max_iter": 200}
QUANTILES = (0.1, 0.5, 0.9)
N_CALIBRATION_FOLDS = 5
TARGET_COVERAGE = 0.80
MIN_COVERAGE = 0.78
GOAL_RATIO = 1.20
END_OF_LIFE = 40
WATCH = {("DS06", 7), ("DS08a-009", 12), ("DS08c-008", 7)}


def booster(quantile: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, random_state=SEED, **SETTINGS
    )


def fit_values(learn: pd.DataFrame, features: list[str], quantiles=QUANTILES) -> list:
    return [booster(q).fit(learn[features], learn["rul"]) for q in quantiles]


def widening(learn: pd.DataFrame, features: list[str]) -> float:
    """How much to widen low-high so it catches 80% on engines held aside (learning engines only)."""
    engines = learn["engine"].unique()
    misses = []
    for train_idx, held_idx in KFold(N_CALIBRATION_FOLDS, shuffle=True, random_state=SEED).split(
        engines
    ):
        train = learn[learn["engine"].isin(engines[train_idx])]
        held = learn[learn["engine"].isin(engines[held_idx])]
        low, high = (m.predict(held[features]) for m in fit_values(train, features, (0.1, 0.9)))
        low, high = np.minimum(low, high), np.maximum(low, high)
        real = held["rul"].to_numpy()
        misses.append(np.maximum(low - real, real - high))
    return float(np.quantile(np.concatenate(misses), TARGET_COVERAGE, method="higher"))


def predict(models: list, rows: pd.DataFrame, features: list[str], extra: float) -> pd.DataFrame:
    values = np.sort(np.column_stack([m.predict(rows[features]) for m in models]), axis=1)
    return rows[["engine", "cycle"]].assign(
        low=values[:, 0] - extra, middle=values[:, 1], high=values[:, 2] + extra
    )


def versions_from(engines: pd.DataFrame) -> dict[int, set]:
    train = engines[engines["split"] == "dev"]
    order = train.groupby("stage")["first_week"].min().sort_values().index.tolist()
    versions = {1: set(train.loc[train["role"] == "initial_training", "engine"])}
    for version in range(2, len(order) + 1):
        versions[version] = set(train.loc[train["stage"].isin(order[:version]), "engine"])
    return versions


def rmse(errors) -> float:
    errors = np.asarray(errors, dtype=float)
    return float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")


def scores(frame: pd.DataFrame, column: str = "middle") -> dict:
    worn = frame[frame["health_state"] == 0]
    end = worn[worn["rul"] <= END_OF_LIFE]
    inside = (worn["rul"] >= worn["low"]) & (worn["rul"] <= worn["high"])
    return {
        "flights": len(worn),
        "rmse_worn": rmse(worn[column] - worn["rul"]),
        "rmse_end": rmse(end[column] - end["rul"]),
        "coverage_worn": float(inside.mean()),
        "width_worn": float((worn["high"] - worn["low"]).mean()),
        "bias_worn": float((worn[column] - worn["rul"]).mean()),
    }


def main() -> None:
    moments = pd.read_parquet(MOMENTS_FILE)
    moments["new_flight"] = (moments["t"] == 0).astype(np.float32)
    schedule = pd.read_csv(SCHEDULE_FILE)
    flights = schedule[["engine", "cycle", "week", "split", "stage", "role", "file", "unit"]]
    engines = schedule.groupby("engine", as_index=False).agg(
        file=("file", "first"),
        unit=("unit", "first"),
        split=("split", "first"),
        stage=("stage", "first"),
        role=("role", "first"),
        first_week=("week", "min"),
        last_week=("week", "max"),
    )
    versions = versions_from(engines)
    last_week = engines.set_index("engine")["last_week"]

    parts, full = [], None
    for version, known in versions.items():
        start = PROMOTION_WEEK[version]
        end = PROMOTION_WEEK.get(version + 1, 10_000)
        unfinished = [e for e in known if version > 1 and last_week[e] >= start]
        if unfinished:
            raise ValueError(
                f"version {version}: engines not finished by week {start}: {unfinished}"
            )

        healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(known)])
        table = d.flight_table(healthy.residuals(moments), engines[["file", "unit", "engine"]])
        table = table.merge(
            flights[["engine", "cycle", "week", "split", "stage"]], on=["engine", "cycle"]
        )
        features = [c for c in table.columns if c not in [*d.NOT_INPUTS, "week", "split", "stage"]]
        learn = table[table["engine"].isin(known)]
        extra = widening(learn, features)
        models = fit_values(learn, features)

        active = table[
            (table["week"] >= start) & (table["week"] < end) & ~table["engine"].isin(known)
        ]
        part = predict(models, active, features, extra).merge(
            active[["engine", "cycle", "rul", "health_state", "split", "stage", "week"]],
            on=["engine", "cycle"],
        )
        part["version"] = version
        parts.append(part)
        print(
            f"version {version}: learned {len(known)} engines, widened by {extra:.1f}, "
            f"predicted {len(part)} flights (weeks {start}-{min(end, 999) - 1})"
        )

        if version == max(versions):  # the full model: all 60 training engines
            judges = table[table["split"] == "test"]
            full = predict(models, judges, features, extra).rename(
                columns={"low": "full_low", "middle": "full", "high": "full_high"}
            )

    results = pd.concat(parts, ignore_index=True).merge(full, on=["engine", "cycle"], how="left")
    results = results.merge(engines[["engine", "file", "unit"]], on="engine")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.round(3).to_csv(OUT_FILE, index=False)

    judges = results[results["split"] == "test"]
    live_training = results[results["split"] == "dev"]
    print("\n=== judges (the final exam), worn flights ===")
    overall = scores(judges)
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in overall.items()})

    print("\nper stage, real time vs full model (accuracy goal: real <= 1.2 x full):")
    rows = []
    for stage, part in judges.groupby("stage", sort=False):
        real, ideal = scores(part), scores(part, "full")
        rows.append(
            {
                "stage": stage,
                "versions": sorted(part["version"].unique()),
                "rmse_worn": real["rmse_worn"],
                "full_rmse_worn": ideal["rmse_worn"],
                "ratio": real["rmse_worn"] / ideal["rmse_worn"],
                "goal_met": real["rmse_worn"] <= GOAL_RATIO * ideal["rmse_worn"],
                "rmse_end": real["rmse_end"],
                "coverage": real["coverage_worn"],
                "width": real["width_worn"],
                "bias": real["bias_worn"],
            }
        )
    per_stage = pd.DataFrame(rows)
    print(per_stage.round(2).to_string(index=False))

    watch = judges[[(f, u) in WATCH for f, u in zip(judges["file"], judges["unit"], strict=True)]]
    print("\nthe 3 engines to watch (worn flights):")
    print(watch.groupby("engine").apply(lambda g: pd.Series(scores(g))).round(2))

    print("\n=== training engines while still flying (unseen by the predicting version) ===")
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in scores(live_training).items()})

    passes = overall["coverage_worn"] >= MIN_COVERAGE
    print(
        f"\ncoverage on judges {overall['coverage_worn']:.2f} -> "
        f"{'passes' if passes else 'fails'} (>= {MIN_COVERAGE}); accuracy goal met in "
        f"{int(per_stage['goal_met'].sum())} of {len(per_stage)} stages"
    )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("rul-final-realtime")
    with mlflow.start_run(run_name="final model, week by week, judges graded once"):
        mlflow.log_params(
            {
                **SETTINGS,
                "promotion_weeks": str(PROMOTION_WEEK),
                "calibration_groups": N_CALIBRATION_FOLDS,
                "judges_used": "once",
            }
        )
        mlflow.log_metrics({f"judges_{k}": v for k, v in overall.items()})
        mlflow.log_artifact(str(OUT_FILE))


if __name__ == "__main__":
    main()
