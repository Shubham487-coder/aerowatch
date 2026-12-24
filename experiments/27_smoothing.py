"""Experiment 27: smoothing boosting's predictions over each engine's recent flights.

True RUL drops by exactly 1 per flight, so the prediction after flight t can be combined with the
engine's earlier predictions shifted by the flights flown since: smoothed(t) = mean over the last
k flights j of (prediction(t - j) - j). Uses only past flights, needs no training.
Uses the saved boosting predictions of experiment 23 (version 7, 4 rounds, test engines).
Choice fixed in advance: k = 5, kept if the worn-flight error drops by at least 3%.
Other k are shown only for interest.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PREDICTIONS = Path("docs/data/error_analysis_predictions.csv")
OUT_FILE = Path("docs/data/smoothing.csv")
CHOSEN_K = 5
SHOWN_K = (1, 3, 5, 10)  # k = 1 means no smoothing
END_OF_LIFE = 40
KEEP_IF_GAIN = 0.03


def rmse(errors) -> float:
    errors = np.asarray(errors, dtype=float)
    return float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")


def smooth(predicted: np.ndarray, k: int) -> np.ndarray:
    """For each flight: mean of (prediction j flights earlier - j), over the last k flights."""
    out = np.empty(len(predicted), dtype=float)
    for t in range(len(predicted)):
        j = np.arange(min(k, t + 1))
        out[t] = np.mean(predicted[t - j] - j)
    return out


def main() -> None:
    data = pd.read_csv(PREDICTIONS).sort_values(["engine", "cycle"]).reset_index(drop=True)
    for k in SHOWN_K:
        data[f"k{k}"] = data.groupby("engine")["predicted"].transform(
            lambda p, k=k: pd.Series(smooth(p.to_numpy(), k), index=p.index)
        )
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    data.round(3).to_csv(OUT_FILE, index=False)

    worn = data["health_state"] == 0
    end = data["rul"] <= END_OF_LIFE
    rows = []
    for k in SHOWN_K:
        error = data[f"k{k}"] - data["rul"]
        label = "no smoothing" if k == 1 else f"k={k}" + (" (chosen)" if k == CHOSEN_K else "")
        rows.append(
            {
                "version": label,
                "rmse_all": rmse(error),
                "rmse_worn": rmse(error[worn]),
                "rmse_end": rmse(error[end]),
            }
        )
    summary = pd.DataFrame(rows).set_index("version")
    print("boosting predictions, version 7, 4 rounds, test engines (in flights):")
    print(summary.round(2))

    by_kind = (
        data[worn]
        .groupby("failure_type")
        .apply(
            lambda g: pd.Series(
                {
                    "no smoothing": rmse(g["k1"] - g["rul"]),
                    f"k={CHOSEN_K}": rmse(g[f"k{CHOSEN_K}"] - g["rul"]),
                }
            )
        )
    )
    print("\nworn flights, by kind of wear:")
    print(by_kind.round(2).sort_values("no smoothing", ascending=False))

    raw = rmse((data["k1"] - data["rul"])[worn])
    chosen = rmse((data[f"k{CHOSEN_K}"] - data["rul"])[worn])
    gain = 1 - chosen / raw
    verdict = "kept" if gain >= KEEP_IF_GAIN else "not kept"
    print(f"\nsmoothing with k={CHOSEN_K}: worn-flight error {gain:.1%} lower -> {verdict}")


if __name__ == "__main__":
    main()
