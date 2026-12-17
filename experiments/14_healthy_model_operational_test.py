"""Experiment 14: does the healthy-engine model work the way it runs in operation?

Part A (design check): for versions v1 to v7, split the known training engines 80/20 per stage
(seed 42). The healthy-engine model (decision 003) and a simple wear reader both learn on the 80%;
the 20% are new engines, scored here.
Part B (judge engines, run once): the design is frozen and the pass lines below were fixed before
running; the result is reported whatever it shows. Each stage's judge engines are scored by the
first version that knows all of that stage's training engines, learning from all of them, exactly
as in the real run.

Scores per engine:
- whether:  how often a worn flight looks more worn than a healthy one   (pass: mean >= 0.90)
- how much: does the wear signal rise in step with the true wear          (pass: mean >= 0.95)
True health values are for grading only.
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
OUT_FILE = Path("docs/data/healthy_model_operational_test.csv")
OUT_JUDGE_FILE = Path("docs/data/healthy_model_judge_test.csv")
KEEP_EVERY = 10
TEST_SHARE = 0.2
SEED = 42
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
PASS_WHETHER = 0.90
PASS_HOW_MUCH = 0.95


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
    if len(versions[1]) != 8 or len(versions[len(stage_order)]) != 60:
        raise ValueError("expected 8 engines in version 1 and 60 in the last version")
    return versions


def load_seconds(engines: pd.DataFrame, split: str) -> pd.DataFrame:
    """Every 10th second of all flights of the given engines, with true health values."""
    parts = []
    for name in engines["file"].unique():
        print(f"reading N-CMAPSS_{name}.h5 ({split})")
        table = load_file(
            RAW_DIR / f"N-CMAPSS_{name}.h5", split, include_health=True, keep_every=KEEP_EVERY
        )
        parts.append(table.merge(engines[["file", "unit"]], on=["file", "unit"]))
    seconds = pd.concat(parts, ignore_index=True)
    if len(seconds[["file", "unit"]].drop_duplicates()) != len(engines):
        raise ValueError(f"not every {split} engine was found in the files")
    return seconds


def answer_key(seconds: pd.DataFrame) -> pd.DataFrame:
    """One row per flight: worn (0/1) and true wear since the engine's first flight.
    For grading only, never for learning."""
    health = [c for c in seconds.columns if c.endswith("_mod")]
    flights = seconds.groupby(["file", "unit", "cycle"], as_index=False).agg(
        health_state=("health_state", "first"), **{c: (c, "mean") for c in health}
    )
    first = flights.groupby(["file", "unit"])[health].transform("first")
    flights["true_wear"] = (flights[health] - first).abs().sum(axis=1)
    flights["worn"] = 1 - flights["health_state"]
    return flights[["file", "unit", "cycle", "worn", "true_wear"]]


def split_80_20(known: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """20% of the engines of every stage (at least 1) become new engines; fixed seed."""
    test = pd.concat(
        group.sample(n=max(1, round(TEST_SHARE * len(group))), random_state=SEED)
        for _, group in known.groupby("stage")
    )
    return known.drop(test.index), test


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


def learn_and_score(
    learn_data: pd.DataFrame,
    learn_key: pd.DataFrame,
    new_data: pd.DataFrame,
    new_key: pd.DataFrame,
) -> pd.DataFrame:
    """Both models learn on learn_data; every engine in new_data is scored. One row per engine."""
    healthy = learn_data[learn_data["health_state"] == 1]
    model = healthy_model().fit(healthy[CONDITIONS], healthy[SENSORS])
    learn_res = flight_residuals(learn_data, model).merge(learn_key, on=["file", "unit", "cycle"])
    new_res = flight_residuals(new_data, model).merge(new_key, on=["file", "unit", "cycle"])

    reader = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    reader.fit(learn_res[SENSORS], learn_res["worn"])

    rows = []
    for (file, unit), engine in new_res.groupby(["file", "unit"]):
        signal = reader.decision_function(engine[SENSORS])
        rows.append(
            {
                "engine": f"{file}/{unit}",
                "whether": roc_auc_score(engine["worn"], signal),
                "how_much": spearmanr(signal, engine["true_wear"])[0],
            }
        )
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame, by: str) -> pd.DataFrame:
    summary = table.groupby(by, sort=False).agg(
        engines=("engine", "size"),
        whether=("whether", "mean"),
        whether_worst=("whether", "min"),
        how_much=("how_much", "mean"),
        how_much_worst=("how_much", "min"),
    )
    summary["passes"] = (summary["whether"] >= PASS_WHETHER) & (
        summary["how_much"] >= PASS_HOW_MUCH
    )
    return summary.round(3)


def part_a(seconds: pd.DataFrame, key: pd.DataFrame, versions: dict) -> None:
    results = []
    for version, known in versions.items():
        learn, new = split_80_20(known)
        scores = learn_and_score(
            seconds.merge(learn[["file", "unit"]], on=["file", "unit"]),
            key,
            seconds.merge(new[["file", "unit"]], on=["file", "unit"]),
            key,
        )
        scores.insert(0, "version", version)
        results.append(scores)
    table = pd.concat(results, ignore_index=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(OUT_FILE, index=False)
    print("\nPart A, 80/20 on training engines, result per version:")
    print(summarise(table, "version"))


def part_b(
    seconds: pd.DataFrame, key: pd.DataFrame, versions: dict, schedule: pd.DataFrame
) -> None:
    judges = (
        schedule[schedule["split"] == "test"]
        .groupby(["file", "unit"], as_index=False)
        .agg(stage=("stage", "first"))
    )
    if len(judges) != 39:
        raise ValueError(f"expected 39 judge engines, found {len(judges)}")
    judge_seconds = load_seconds(judges, "test")
    judge_key = answer_key(judge_seconds)

    all_train = versions[max(versions)]
    results = []
    for stage, stage_judges in judges.groupby("stage", sort=False):
        total = (all_train["stage"] == stage).sum()
        version = min(v for v, k in versions.items() if (k["stage"] == stage).sum() == total)
        known = versions[version]
        scores = learn_and_score(
            seconds.merge(known[["file", "unit"]], on=["file", "unit"]),
            key,
            judge_seconds.merge(stage_judges[["file", "unit"]], on=["file", "unit"]),
            judge_key,
        )
        scores.insert(0, "version", version)
        scores.insert(0, "stage", stage)
        results.append(scores)
    table = pd.concat(results, ignore_index=True).sort_values("version")
    table.round(3).to_csv(OUT_JUDGE_FILE, index=False)
    print("\nPart B, judge engines (run once), result per stage:")
    print(summarise(table, "stage"))
    print("\nall 39 judge engines:")
    print(summarise(table.assign(all="all"), "all"))


def main() -> None:
    schedule = pd.read_csv(SCHEDULE_FILE)
    versions = known_engines_per_version(schedule)
    seconds = load_seconds(versions[max(versions)], "dev")
    key = answer_key(seconds)
    part_a(seconds, key, versions)
    part_b(seconds, key, versions, schedule)


if __name__ == "__main__":
    main()
