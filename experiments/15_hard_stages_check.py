"""Experiment 15: do the two failing judge stages also fail on training engines?

The judge test (experiment 14, part B) failed for drift4 (LPC+HPC) and drift6 (all parts).
This script uses training engines only. For each of these two stages, the version that knows the
stage fully is rebuilt. The stage's training engines are split into two halves; each half takes a
turn as new engines, while both models learn from all other known engines.

Per new engine:
- whether / how much: the same two scores as experiment 14 (simple wear reader)
- sensors_following: how many of the 14 residuals, on their own (no reader), rise or fall in
  step with true wear (|rank correlation| >= 0.8). Many = the residuals carry the wear.
"""

from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from aerowatch.data.load import load_file

RAW_DIR = Path("data/raw")
SCHEDULE_FILE = Path("data/schedule.csv")
OUT_FILE = Path("docs/data/hard_stages_check.csv")
KEEP_EVERY = 10
SEED = 42
HARD_STAGES = ["drift4_LPC+HPC", "drift6_all_parts"]
FOLLOW_LINE = 0.8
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


def known_engines_per_version(schedule: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Version 1 knows the 8 initial engines; each next version adds the next training stage."""
    train = schedule[schedule["split"] == "dev"]
    engines = train.groupby(["file", "unit"], as_index=False).agg(
        stage=("stage", "first"), role=("role", "first"), first_day=("day", "min")
    )
    stage_order = engines.groupby("stage")["first_day"].min().sort_values().index.tolist()
    versions = {1: engines[engines["role"] == "initial_training"]}
    for version in range(2, len(stage_order) + 1):
        versions[version] = engines[engines["stage"].isin(stage_order[:version])]
    return versions


def load_seconds(engines: pd.DataFrame) -> pd.DataFrame:
    """Every 10th second of all flights of the training engines, with true health values."""
    parts = []
    for name in engines["file"].unique():
        print(f"reading N-CMAPSS_{name}.h5")
        table = load_file(
            RAW_DIR / f"N-CMAPSS_{name}.h5", "dev", include_health=True, keep_every=KEEP_EVERY
        )
        parts.append(table.merge(engines[["file", "unit"]], on=["file", "unit"]))
    return pd.concat(parts, ignore_index=True)


def answer_key(seconds: pd.DataFrame) -> pd.DataFrame:
    """One row per flight: worn (0/1) and true wear since the engine's first flight (grading only)."""
    health = [c for c in seconds.columns if c.endswith("_mod")]
    flights = seconds.groupby(["file", "unit", "cycle"], as_index=False).agg(
        health_state=("health_state", "first"), **{c: (c, "mean") for c in health}
    )
    first = flights.groupby(["file", "unit"])[health].transform("first")
    flights["true_wear"] = (flights[health] - first).abs().sum(axis=1)
    flights["worn"] = 1 - flights["health_state"]
    return flights[["file", "unit", "cycle", "worn", "true_wear"]]


def healthy_model():
    """Decision 003: scaled flight conditions, squares and pairs (scaled again), ridge fit."""
    return make_pipeline(
        StandardScaler(), PolynomialFeatures(degree=2), StandardScaler(), Ridge(alpha=1.0)
    )


def flight_residuals(data: pd.DataFrame, model) -> pd.DataFrame:
    """Residual = real reading − healthy prediction, per moment, then averaged per flight."""
    res = data[["file", "unit", "cycle"]].copy()
    res[SENSORS] = data[SENSORS].to_numpy() - model.predict(data[CONDITIONS])
    return res.groupby(["file", "unit", "cycle"], as_index=False)[SENSORS].mean()


def score_new_engines(
    learn_data: pd.DataFrame, new_data: pd.DataFrame, key: pd.DataFrame
) -> pd.DataFrame:
    """Both models learn on learn_data; every engine in new_data is scored."""
    healthy = learn_data[learn_data["health_state"] == 1]
    model = healthy_model().fit(healthy[CONDITIONS], healthy[SENSORS])
    learn_res = flight_residuals(learn_data, model).merge(key, on=["file", "unit", "cycle"])
    new_res = flight_residuals(new_data, model).merge(key, on=["file", "unit", "cycle"])

    reader = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    reader.fit(learn_res[SENSORS], learn_res["worn"])

    rows = []
    for (file, unit), engine in new_res.groupby(["file", "unit"]):
        signal = reader.decision_function(engine[SENSORS])
        follow = {s: spearmanr(engine[s], engine["true_wear"])[0] for s in SENSORS}
        best = max(follow, key=lambda s: abs(follow[s]))
        rows.append(
            {
                "engine": f"{file}/{unit}",
                "whether": roc_auc_score(engine["worn"], signal),
                "how_much": spearmanr(signal, engine["true_wear"])[0],
                "sensors_following": sum(abs(r) >= FOLLOW_LINE for r in follow.values()),
                "best_sensor": best,
                "best_follow": follow[best],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    schedule = pd.read_csv(SCHEDULE_FILE)
    versions = known_engines_per_version(schedule)
    all_train = versions[max(versions)]
    seconds = load_seconds(all_train)
    key = answer_key(seconds)

    results = []
    for stage in HARD_STAGES:
        total = (all_train["stage"] == stage).sum()
        version = min(v for v, k in versions.items() if (k["stage"] == stage).sum() == total)
        known = versions[version]
        stage_engines = known[known["stage"] == stage].sample(frac=1, random_state=SEED)
        print(f"{stage}: version {version}, {len(stage_engines)} training engines")
        for new in (stage_engines.iloc[::2], stage_engines.iloc[1::2]):
            learn = known.drop(new.index)
            scores = score_new_engines(
                seconds.merge(learn[["file", "unit"]], on=["file", "unit"]),
                seconds.merge(new[["file", "unit"]], on=["file", "unit"]),
                key,
            )
            scores.insert(0, "stage", stage)
            results.append(scores)
    table = pd.concat(results, ignore_index=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(OUT_FILE, index=False)

    print("\nper engine:")
    print(table.round(3).to_string(index=False))
    print("\nper stage (mean):")
    print(table.groupby("stage")[["whether", "how_much", "sensors_following"]].mean().round(3))


if __name__ == "__main__":
    main()
