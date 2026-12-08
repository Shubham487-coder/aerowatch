"""Build the replay calendar for all 99 engines: which flight is flown on which day and week.

Rules (Phase 1 drift plan):
1. Training engines (split dev) arrive in a fixed order of stages: start, then drifts 1 to 6.
   The next stage's training engines start the day after the previous stage's last training flight.
2. Each engine flies one flight per day, always in its true order.
3. The first model learns from 8 of the 12 start training engines;
   the other 4 fly first (quiet start).
4. Judge engines (split test) fly as future engines of their kind, only after that stage's training
   engines have finished (all their true RUL is known) plus JUDGE_DELAY_DAYS for training on them.
   Judge engines are never trained on, in any phase.
"""

from pathlib import Path

import numpy as np
import pandas as pd

UNITS_FILE = Path("docs/data/units.csv")
LABELS_FILE = Path("docs/data/engine_failure_types.csv")
OUT_FILE = Path("data/schedule.csv")
SEED = 42
N_INITIAL_TRAINING = 8
FLIGHTS_PER_DAY = 1
JUDGE_DELAY_DAYS = (
    28  # retrain + fair comparison + shadow, before the judge engines of a kind arrive
)

TURBINE = {"HPT", "HPT+LPT", "LPT"}
ORDER = [
    "start",
    "drift1_medium",
    "drift2_short",
    "drift3_HPC",
    "drift4_LPC+HPC",
    "drift5_fan",
    "drift6_all_parts",
]
EXPECTED = {
    "dev": {
        "start": 12,
        "drift1_medium": 8,
        "drift2_short": 7,
        "drift3_HPC": 6,
        "drift4_LPC+HPC": 6,
        "drift5_fan": 6,
        "drift6_all_parts": 15,
    },
    "test": {
        "start": 6,
        "drift1_medium": 4,
        "drift2_short": 7,
        "drift3_HPC": 4,
        "drift4_LPC+HPC": 4,
        "drift5_fan": 4,
        "drift6_all_parts": 10,
    },
}
COLUMNS = [
    "week",
    "day",
    "stage",
    "role",
    "engine",
    "file",
    "split",
    "unit",
    "cycle",
    "flight_class",
    "failure_type",
]


def stage_of(failure_type: str, flight_class: int) -> str:
    """Put one engine into its stage of the drift plan."""
    if failure_type in TURBINE:
        return {3: "start", 2: "drift1_medium", 1: "drift2_short"}[flight_class]
    return {
        "HPC": "drift3_HPC",
        "LPC+HPC": "drift4_LPC+HPC",
        "fan": "drift5_fan",
        "All parts": "drift6_all_parts",
    }[failure_type]


def load_engines() -> pd.DataFrame:
    """All 99 engines with their stage, checked against the plan."""
    keys = ["file", "split", "unit"]
    engines = pd.read_csv(UNITS_FILE).merge(
        pd.read_csv(LABELS_FILE)[[*keys, "failure_type"]],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    if len(engines) != 99 or engines["failure_type"].isna().any():
        raise ValueError(
            "Engine table and failure-type labels do not match one to one (99 engines)"
        )
    engines["stage"] = [
        stage_of(f, c)
        for f, c in zip(engines["failure_type"], engines["flight_class"], strict=True)
    ]
    engines["engine"] = engines["file"] + "/" + engines["unit"].astype(str)
    for split, expected in EXPECTED.items():
        counts = engines.loc[engines["split"] == split, "stage"].value_counts().to_dict()
        if counts != expected:
            raise ValueError(f"{split} engines per stage differ from the plan: {counts}")
    spot_check = ["DS02-006/2", "DS02-006/5", "DS02-006/10", "DS04/1", "DS05/1"]
    print("Spot check (DS02 2, 5, 10 must be HPT; DS04 must be fan; DS05 must be HPC):")
    print(
        engines.loc[
            engines["engine"].isin(spot_check),
            ["engine", "split", "flight_class", "failure_type", "stage"],
        ].to_string(index=False)
    )
    print()
    if not (engines["last_cycle"] - engines["first_cycle"] + 1 == engines["n_flights"]).all():
        raise ValueError("Some engine's flight numbers are not consecutive")
    return engines


def assign_roles(engines: pd.DataFrame) -> pd.DataFrame:
    """Give every engine a role: initial_training, replay_train or replay_judge."""
    start = np.sort(
        engines.loc[
            (engines["split"] == "dev") & (engines["stage"] == "start"), "engine"
        ].to_numpy()
    )
    chosen = set(np.random.default_rng(SEED).choice(start, size=N_INITIAL_TRAINING, replace=False))
    engines["role"] = np.select(
        [engines["split"] == "test", engines["engine"].isin(chosen)],
        ["replay_judge", "initial_training"],
        default="replay_train",
    )
    return engines


def place(group: pd.DataFrame, first_day: int, rows: list[dict]) -> int:
    """Let a group fly side by side from first_day, one flight a day each. Returns the last day."""
    last_day = first_day
    for e in group.itertuples():
        for k, cycle in enumerate(range(e.first_cycle, e.last_cycle + 1)):
            day = first_day + k // FLIGHTS_PER_DAY
            rows.append(
                {
                    "day": day,
                    "stage": e.stage,
                    "role": e.role,
                    "engine": e.engine,
                    "file": e.file,
                    "split": e.split,
                    "unit": e.unit,
                    "cycle": cycle,
                    "flight_class": e.flight_class,
                    "failure_type": e.failure_type,
                }
            )
            last_day = max(last_day, day)
    return last_day


def build(engines: pd.DataFrame) -> pd.DataFrame:
    """One row per flight of all 99 engines."""
    rows: list[dict] = []
    train_end: dict[str, int] = {}
    day = 1
    for stage in ORDER:
        group = engines[(engines["stage"] == stage) & (engines["role"] == "replay_train")]
        train_end[stage] = place(group, day, rows)
        day = train_end[stage] + 1
    for stage in ORDER:
        group = engines[(engines["stage"] == stage) & (engines["role"] == "replay_judge")]
        place(group, train_end[stage] + 1 + JUDGE_DELAY_DAYS, rows)
    place(engines[engines["role"] == "initial_training"], 0, rows)

    schedule = pd.DataFrame(rows)
    schedule.loc[schedule["role"] == "initial_training", "day"] = 0
    schedule["week"] = np.where(schedule["day"] > 0, (schedule["day"] - 1) // 7 + 1, 0)
    return schedule[COLUMNS].sort_values(["day", "engine", "cycle"]).reset_index(drop=True)


def check(schedule: pd.DataFrame) -> None:
    """Every flight once, judges never trained on, true order, no gaps."""
    if len(schedule) != 7473 or schedule["engine"].nunique() != 99:
        raise ValueError(f"Expected 7,473 flights of 99 engines, found {len(schedule)}")
    if (schedule.loc[schedule["role"] == "replay_judge", "split"] != "test").any():
        raise ValueError("A judge row is not a test engine")
    if (schedule.loc[schedule["role"] != "replay_judge", "split"] != "dev").any():
        raise ValueError("A test (judge) engine is marked for training")
    if schedule.duplicated(["engine", "cycle"]).any():
        raise ValueError("A flight appears twice")
    if (schedule.groupby("engine")["stage"].nunique() != 1).any():
        raise ValueError("An engine appears in more than one stage")

    replay = schedule[schedule["role"] != "initial_training"].sort_values(["engine", "cycle"])
    if (replay.groupby("engine")["day"].diff().dropna() <= 0).any():
        raise ValueError("An engine's flights are not in their true order")
    if (
        replay.groupby("engine")["day"].diff().dropna() != FLIGHTS_PER_DAY**-1
    ).any() and FLIGHTS_PER_DAY == 1:
        raise ValueError(
            "An engine has a gap: a flight is not exactly one day after the previous one"
        )
    group_starts = (
        replay.groupby(["stage", "role", "engine"])["day"]
        .min()
        .groupby(["stage", "role"])
        .nunique()
    )
    if (group_starts != 1).any():
        raise ValueError(
            "Engines of the same group do not all start on the same day: "
            f"{group_starts[group_starts != 1]}"
        )

    train_last = schedule[schedule["role"] == "replay_train"].groupby("stage")["day"].max()
    judge_first = schedule[schedule["role"] == "replay_judge"].groupby("stage")["day"].min()
    if (judge_first.reindex(train_last.index) <= train_last).any():
        raise ValueError("A stage's judge engines start before its training engines have finished")


def main() -> None:
    """Build, check, save and summarise the calendar."""
    schedule = build(assign_roles(load_engines()))
    check(schedule)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    schedule.to_csv(OUT_FILE, index=False)

    order = {s: i for i, s in enumerate(ORDER)}
    summary = (
        schedule.groupby(["stage", "role"])
        .agg(
            engines=("engine", "nunique"),
            flights=("cycle", "size"),
            first_week=("week", "min"),
            last_week=("week", "max"),
        )
        .reset_index()
    )
    summary["stage_order"] = summary["stage"].map(order)
    summary = summary.sort_values(["stage_order", "first_week"]).drop(columns="stage_order")
    print(summary.to_string(index=False))
    print(
        f"\nReplay length: {schedule['week'].max()} weeks. "
        f"Saved {len(schedule)} flights to {OUT_FILE}"
    )


if __name__ == "__main__":
    main()
