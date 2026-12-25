"""Experiment 35: the project code (build_flight_table + RulModel) checked on the real data.

Part A, fallback choice (training engines only, as experiment 33): versions v1-v7, their known
training engines in 4 rounds by engine (seed 42). A stage-wise widening needs at least 20
held-aside flights (as experiment 34) or at least 100 (planned fallback).
Rule fixed in advance: 100 is adopted if v1's coverage moves closer to 0.80 and no group of true
flights left falls below 0.75 over v1-v7. Judges are not used for this choice.
Part B, reproduction: the week-by-week replay of experiment 34 with the project code and 20.
It must give experiment 34's judge numbers (worn flights: RMSE 5.72, coverage 0.80, width 15.5).
If part A adopts 100, the replay runs once more with 100 for the final numbers (disclosed).
Part C, comparison with published work, from the same predictions: all judge flights (not only
worn), per file, and the PHM 2021 challenge score (0.5 x RMSE + 0.5 x NASA score).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import HealthyEngineModel
from aerowatch.models.rul import RulModel

MOMENTS_FILE = Path("data/processed/moments.parquet")
SCHEDULE_FILE = Path("data/schedule.csv")
OUT_FILE = Path("docs/data/project_code_check.csv")
SEED = 42
N_ROUNDS = 4
PROMOTION_WEEK = {1: 0, 2: 30, 3: 45, 4: 59, 5: 73, 6: 87, 7: 101}  # from the Phase 1 replay
FALLBACKS = (20, 100)
TARGET, MIN_GROUP_COVERAGE = 0.80, 0.75
TRUE_BINS = [0, 10, 20, 40, 60, 200]
TRUE_LABELS = ["1-10 left", "11-20 left", "21-40 left", "41-60 left", "over 60 left"]
KEYS = ["file", "unit", "cycle"]
EXPERIMENT_34 = {"rmse": 5.72, "coverage": 0.80, "width": 15.5}


def rmse(errors) -> float:
    errors = np.asarray(errors, dtype=float)
    return float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")


def nasa_score(middle, rul) -> float:
    """PHM 2021 challenge: mean of exp(a * |miss|) - 1; a = 1/10 if too late, 1/13 if too early."""
    miss = np.asarray(middle, dtype=float) - np.asarray(rul, dtype=float)
    a = np.where(miss > 0, 1 / 10, 1 / 13)
    return float(np.mean(np.exp(a * np.abs(miss)) - 1))


def scores(frame: pd.DataFrame) -> dict:
    inside = (frame["rul"] >= frame["low"]) & (frame["rul"] <= frame["high"])
    return {
        "flights": len(frame),
        "rmse": rmse(frame["middle"] - frame["rul"]),
        "typical_miss": float(np.median(np.abs(frame["middle"] - frame["rul"]))),
        "coverage": float(inside.mean()),
        "width": float((frame["high"] - frame["low"]).mean()),
        "bias": float((frame["middle"] - frame["rul"]).mean()),
    }


def rounded(values: dict) -> dict:
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in values.items()}


def engine_list(schedule: pd.DataFrame) -> pd.DataFrame:
    return schedule.groupby("engine", as_index=False).agg(
        file=("file", "first"),
        unit=("unit", "first"),
        split=("split", "first"),
        stage=("stage", "first"),
        role=("role", "first"),
        first_week=("week", "min"),
        last_week=("week", "max"),
    )


def versions_from(engines: pd.DataFrame) -> dict[int, set]:
    train = engines[engines["split"] == "dev"]
    order = train.groupby("stage")["first_week"].min().sort_values().index.tolist()
    versions = {1: set(train.loc[train["role"] == "initial_training", "engine"])}
    for version in range(2, len(order) + 1):
        versions[version] = set(train.loc[train["stage"].isin(order[:version]), "engine"])
    return versions


def flight_table(moments, healthy, schedule) -> pd.DataFrame:
    table = build_flight_table(moments, healthy, with_label=False)
    columns = ["engine", "week", "split", "stage"]
    return table.merge(schedule[[*KEYS, *columns]], on=KEYS)


# ---------- part A: fallback choice on training engines ----------
def part_a(moments: pd.DataFrame, schedule: pd.DataFrame, engines: pd.DataFrame) -> int:
    dev = moments[moments["split"] == "dev"]
    parts = []
    for version, known_set in versions_from(engines).items():
        known = engines[engines["engine"].isin(known_set)].reset_index(drop=True)
        data = dev[dev["engine"].isin(known_set)]
        folds = StratifiedKFold(n_splits=N_ROUNDS, shuffle=True, random_state=SEED)
        for learn_idx, _ in folds.split(known, known["stage"]):
            learn_engines = set(known.loc[learn_idx, "engine"])
            healthy = HealthyEngineModel().fit(data[data["engine"].isin(learn_engines)])
            table = flight_table(data, healthy, schedule)
            learn = table[table["engine"].isin(learn_engines)]
            test = table[~table["engine"].isin(learn_engines) & (table["health_state"] == 0)]
            for fallback in FALLBACKS:
                result = RulModel(min_stage_flights=fallback).fit(learn).predict(test)
                parts.append(
                    result.assign(version=version, fallback=fallback, rul=test["rul"].to_numpy())
                )
        print(f"part A: version {version} done")

    results = pd.concat(parts, ignore_index=True)
    results["left"] = pd.cut(
        results["rul"], bins=TRUE_BINS, labels=TRUE_LABELS, include_lowest=True
    )
    by_version = results.groupby(["fallback", "version"]).apply(lambda g: pd.Series(scores(g)))
    by_left = results.groupby(["fallback", "left"], observed=True).apply(
        lambda g: pd.Series(scores(g))
    )
    print("\ntraining engines, worn flights, by version (fallback 20 vs 100):")
    print(by_version[["flights", "coverage", "width", "rmse"]].round(2))
    print("\nby true flights left, versions v1-v7:")
    print(by_left[["flights", "coverage", "width"]].round(2))

    v1_gap = {f: abs(by_version.loc[(f, 1), "coverage"] - TARGET) for f in FALLBACKS}
    lowest = by_left.loc[100, "coverage"].min()
    adopted = v1_gap[100] < v1_gap[20] and lowest >= MIN_GROUP_COVERAGE
    print(
        f"\nv1 coverage gap to 0.80: 20 -> {v1_gap[20]:.2f}, 100 -> {v1_gap[100]:.2f}; "
        f"lowest group coverage with 100: {lowest:.2f}; "
        f"fallback 100 {'adopted' if adopted else 'not adopted'}"
    )
    return 100 if adopted else 20


# ---------- part B: week-by-week replay with the project code ----------
def replay(moments, schedule, engines, fallback: int) -> pd.DataFrame:
    versions = versions_from(engines)
    last_week = engines.set_index("engine")["last_week"]
    parts = []
    for version, known in versions.items():
        start, end = PROMOTION_WEEK[version], PROMOTION_WEEK.get(version + 1, 10_000)
        if version > 1 and any(last_week[e] >= start for e in known):
            raise ValueError(f"version {version}: an engine has not finished by week {start}")
        healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(known)])
        table = flight_table(moments, healthy, schedule)
        model = RulModel(min_stage_flights=fallback).fit(table[table["engine"].isin(known)])
        active = table[
            (table["week"] >= start) & (table["week"] < end) & ~table["engine"].isin(known)
        ]
        columns = ["file", "unit", "engine", "cycle", "rul", "health_state", "split", "stage"]
        parts.append(model.predict(active).join(active[columns]).assign(version=version))
        print(f"replay ({fallback}): version {version}, margins {model.stage_margins.round(1)}")
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    moments = pd.read_parquet(MOMENTS_FILE)
    schedule = pd.read_csv(SCHEDULE_FILE)
    engines = engine_list(schedule)

    fallback = part_a(moments, schedule, engines)

    results = replay(moments, schedule, engines, 20)
    judges = results[results["split"] == "test"]
    worn = scores(judges[judges["health_state"] == 0])
    print("\n=== part B: judges, worn flights, project code (fallback 20) ===")
    print(rounded(worn))
    same = all(abs(worn[k] - v) <= 0.05 for k, v in EXPERIMENT_34.items())
    print(f"experiment 34: {EXPERIMENT_34} -> {'reproduced' if same else 'DIFFERENT, check'}")

    if fallback == 100:
        results = replay(moments, schedule, engines, 100)
        judges = results[results["split"] == "test"]
        print("\n=== final numbers with fallback 100: judges, worn flights ===")
        print(rounded(scores(judges[judges["health_state"] == 0])))
        print(rounded(scores(judges[judges["stage"] == "start"])) | {"stage": "start"})

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.round(3).to_csv(OUT_FILE, index=False)

    print("\n=== part C: comparison measures, judges ===")
    for label, frame in (("worn flights", judges[judges["health_state"] == 0]), ("all", judges)):
        nasa = nasa_score(frame["middle"], frame["rul"])
        challenge = 0.5 * rmse(frame["middle"] - frame["rul"]) + 0.5 * nasa
        print(
            f"{label}: {rounded(scores(frame))}, NASA score {nasa:.2f}, "
            f"challenge score {challenge:.2f}"
        )
    print("\nper file, all judge flights:")
    per_file = judges.groupby("file").apply(
        lambda g: pd.Series({**scores(g), "nasa": nasa_score(g["middle"], g["rul"])})
    )
    print(per_file[["flights", "rmse", "nasa", "coverage"]].round(2))


if __name__ == "__main__":
    main()
