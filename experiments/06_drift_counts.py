"""Drift study, part 3a: label each engine by the parts that really wore out, then count engines and flights."""

from pathlib import Path

import pandas as pd

UNITS_FILE = Path("docs/data/units.csv")
CHANGES_FILE = Path("docs/data/health_changes.csv")
LABELS_FILE = Path("docs/data/engine_failure_types.csv")
COUNTS_FILE = Path("docs/data/engine_counts.csv")

PARTS = ["fan", "LPC", "HPC", "HPT", "LPT"]
WORN_THRESHOLD = 0.001  # untouched parts change by 0; worn parts by at least 0.0117

# Only used as a cross-check (Arias Chao et al., Data 2021)
PAPER_SAYS = {
    "DS01-005": "HPT",
    "DS02-006": "HPT+LPT",
    "DS03-012": "HPT+LPT",
    "DS04": "fan",
    "DS05": "HPC",
    "DS06": "LPC+HPC",
    "DS07": "LPT",
    "DS08a-009": "All parts",
    "DS08c-008": "All parts",
}
FLIGHT_TYPE = {1: "short", 2: "medium", 3: "long"}
COLUMNS = ["short", "medium", "long", "total"]


def label_engines(changes: pd.DataFrame) -> pd.DataFrame:
    """Give each engine a failure type made of the parts whose health changed."""
    part_change = pd.DataFrame(
        {part: changes.filter(like=f"{part}_").abs().max(axis=1) for part in PARTS}
    )
    worn = part_change > WORN_THRESHOLD
    values = part_change.to_numpy()
    print(f"Largest change of a part counted as NOT worn: {values[~worn.to_numpy()].max():.6f}")
    print(f"Smallest change of a part counted as worn:    {values[worn.to_numpy()].min():.6f}")

    names = worn.apply(lambda row: "+".join(p for p in PARTS if row[p]) or "none", axis=1)
    labels = changes[["file", "split", "unit"]].copy()
    labels["failure_type"] = names.replace({"+".join(PARTS): "All parts"})
    labels["paper_says"] = labels["file"].map(PAPER_SAYS)

    different = labels[labels["failure_type"] != labels["paper_says"]]
    print(f"\nEngines where the data differs from the paper: {len(different)}")
    if len(different) > 0:
        print(different.to_string(index=False))
    return labels


def main() -> None:
    """Label engines from the data, then count engines and flights per failure type and flight type."""
    labels = label_engines(pd.read_csv(CHANGES_FILE))
    labels.to_csv(LABELS_FILE, index=False)

    units = pd.read_csv(UNITS_FILE).merge(labels, on=["file", "split", "unit"], how="inner")
    if len(units) != 99:
        raise RuntimeError(f"Expected 99 engines after joining the tables, found {len(units)}")
    units["flight_type"] = units["flight_class"].map(FLIGHT_TYPE)

    for split in ["dev", "test"]:
        part = units[units["split"] == split]
        engines = pd.crosstab(
            part["failure_type"], part["flight_type"], margins=True, margins_name="total"
        ).reindex(columns=COLUMNS, fill_value=0)
        flights = (
            pd.crosstab(
                part["failure_type"],
                part["flight_type"],
                values=part["n_flights"],
                aggfunc="sum",
                margins=True,
                margins_name="total",
            )
            .reindex(columns=COLUMNS)
            .fillna(0)
            .astype(int)
        )
        print(f"\n=== {split}: number of ENGINES ===\n{engines}")
        print(f"\n=== {split}: number of FLIGHTS ===\n{flights}")

    counts = (
        units.groupby(["split", "failure_type", "flight_type"])
        .agg(engines=("unit", "size"), flights=("n_flights", "sum"))
        .reset_index()
    )
    counts.to_csv(COUNTS_FILE, index=False)
    print(f"\nSaved labels to {LABELS_FILE} and counts to {COUNTS_FILE}")


if __name__ == "__main__":
    main()
