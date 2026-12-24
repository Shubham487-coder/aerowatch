"""Experiment 32: how useful are the final model's predictions? Judges, by flights left.

Reads the saved predictions of experiment 31 (real time, week by week, judges graded once).
For worn flights of the judge engines, by remaining life: RMSE, typical miss (median absolute
error), share within 5 flights, coverage and width of the low-high range.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PREDICTIONS = Path("docs/data/final_realtime_predictions.csv")
BINS = [0, 10, 20, 40, 60, 200]
LABELS = ["1-10 left", "11-20 left", "21-40 left", "41-60 left", "over 60 left"]


def summary(frame: pd.DataFrame) -> pd.Series:
    error = frame["middle"] - frame["rul"]
    inside = (frame["rul"] >= frame["low"]) & (frame["rul"] <= frame["high"])
    return pd.Series(
        {
            "flights": len(frame),
            "rmse": np.sqrt(np.mean(error**2)),
            "typical_miss": np.median(np.abs(error)),
            "within_5_flights": np.mean(np.abs(error) <= 5),
            "coverage": inside.mean(),
            "width": (frame["high"] - frame["low"]).mean(),
        }
    )


def main() -> None:
    data = pd.read_csv(PREDICTIONS)
    judges = data[(data["split"] == "test") & (data["health_state"] == 0)].copy()
    judges["left"] = pd.cut(
        judges["rul"], bins=BINS, labels=LABELS, include_lowest=True, right=True
    )
    print("judge engines, worn flights, by flights left:")
    table = judges.groupby("left", observed=True).apply(summary)
    print(table.round(2))
    print("\nall worn judge flights:")
    print(summary(judges).round(2).to_string())


if __name__ == "__main__":
    main()
