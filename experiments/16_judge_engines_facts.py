"""Experiment 16: what makes the failing judge engines different? Plain facts only, no models.

Compares the training and judge engines of the two stages that failed on judges (experiment 14,
part B) on simple facts already saved: life length, healthy flights, and the share of short,
medium and long flights. Each judge engine's Part B scores are shown next to its facts.
"""

import pandas as pd

STAGES = ["drift4_LPC+HPC", "drift6_all_parts"]

schedule = pd.read_csv("data/schedule.csv")
healthy = pd.read_csv("docs/data/healthy_phase.csv")
judge = pd.read_csv("docs/data/healthy_model_judge_test.csv").assign(split="test")

facts = (
    schedule[schedule["stage"].isin(STAGES)]
    .groupby(["stage", "split", "file", "unit"], as_index=False)
    .agg(
        flights=("cycle", "size"),
        short=("flight_class", lambda c: (c == 1).mean()),
        medium=("flight_class", lambda c: (c == 2).mean()),
        long=("flight_class", lambda c: (c == 3).mean()),
    )
)
facts = facts.merge(
    healthy[["file", "unit", "split", "healthy_flights"]], on=["file", "unit", "split"]
)
facts["engine"] = facts["file"] + "/" + facts["unit"].astype(str)
facts = facts.merge(
    judge[["engine", "split", "whether", "how_much"]], on=["engine", "split"], how="left"
)

columns = [
    "split",
    "engine",
    "flights",
    "healthy_flights",
    "short",
    "medium",
    "long",
    "whether",
    "how_much",
]
for stage in STAGES:
    print(f"\n{stage}:")
    table = facts[facts["stage"] == stage].sort_values(["split", "how_much"])
    print(table[columns].round(2).to_string(index=False))
