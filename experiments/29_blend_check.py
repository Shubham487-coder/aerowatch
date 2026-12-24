"""Experiment 29: blend of CNN (variant C) and boosting, on the development rounds only.

blend = w * CNN + (1 - w) * boosting. w is chosen here, on development rounds 1-2 (allowed:
that is what they are for). Confirmation rounds 3-4 stay untouched.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DIAGNOSIS = Path("docs/data/cnn_diagnosis.csv")
VARIANT = "C + age and history"
END_OF_LIFE = 40


def rmse(errors) -> float:
    errors = np.asarray(errors, dtype=float)
    return float(np.sqrt(np.mean(errors**2)))


def main() -> None:
    data = pd.read_csv(DIAGNOSIS)
    data = data[data["variant"] == VARIANT]
    end = data["rul"] <= END_OF_LIFE
    rows = []
    for w in np.round(np.linspace(0, 1, 11), 1):
        blend = w * data["cnn"] + (1 - w) * data["boosting"]
        rows.append(
            {
                "cnn_weight": w,
                "rmse_worn": rmse(blend - data["rul"]),
                "rmse_end": rmse((blend - data["rul"])[end]),
            }
        )
    table = pd.DataFrame(rows)
    print("development rounds 1-2, worn flights (cnn_weight 0 = boosting only, 1 = CNN only):")
    print(table.round(2).to_string(index=False))

    best = table.loc[table["rmse_worn"].idxmin(), "cnn_weight"]
    data = data.assign(blend=best * data["cnn"] + (1 - best) * data["boosting"])
    by_kind = data.groupby("kind").apply(
        lambda g: pd.Series(
            {
                "boosting": rmse(g["boosting"] - g["rul"]),
                "cnn": rmse(g["cnn"] - g["rul"]),
                f"blend w={best}": rmse(g["blend"] - g["rul"]),
            }
        )
    )
    print(f"\nby kind of wear, best weight {best}:")
    print(by_kind.round(2))


if __name__ == "__main__":
    main()
