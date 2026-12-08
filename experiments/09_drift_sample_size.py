"""Drift study, part 3d-1: how many new flights does the alarm need to notice each stage?

Uses only the 9 NASA files (through flights.parquet): no synthetic data, no other sources.
Small random handfuls of real flights are compared with the known world.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

# Borrow the stage plan, the 72 columns and the classifier from script 08, so they live in one place
_spec = importlib.util.spec_from_file_location(
    "visibility", Path(__file__).with_name("08_drift_visibility.py")
)
visibility = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(visibility)

OUT_FILE = Path("docs/data/drift_sample_size.csv")
HANDFUL_SIZES = [10, 20, 40, 80]
LIFE_PARTS = {"any time in life": (0.0, 1.0), "first third of life": (0.0, 1 / 3)}
N_REPEATS = 15
FRESH_SHARE = 0.3  # share of known engines kept aside to measure normal noise
MAX_REFERENCE = 600  # known flights used as the reference, to keep it fast
SEED = 7


def load() -> pd.DataFrame:
    """Training-engine flights: engine, stage, position in life (0 = first flight), 72 real columns."""
    keys = ["file", "split", "unit"]
    flights = pd.read_parquet(visibility.FLIGHTS_FILE)
    engines = pd.read_csv(visibility.UNITS_FILE)[[*keys, "flight_class", "n_flights"]].merge(
        pd.read_csv(visibility.LABELS_FILE)[[*keys, "failure_type"]], on=keys
    )
    engines = engines[engines["split"] == "dev"].copy()
    engines["stage"] = [
        visibility.stage_of(f, c)
        for f, c in zip(engines["failure_type"], engines["flight_class"], strict=True)
    ]
    engines["engine"] = engines["file"] + "/" + engines["unit"].astype(str)

    flights = flights.merge(engines[[*keys, "engine", "stage", "n_flights"]], on=keys, how="inner")
    if len(flights) != 4535:
        raise ValueError(f"Expected 4,535 training flights, found {len(flights)}")
    flights["life_position"] = (flights["cycle"] - 1) / flights["n_flights"]
    return flights[["engine", "stage", "life_position", *visibility.FEATURES]]


def handful(
    pool: pd.DataFrame, size: int, life: tuple[float, float], rng: np.random.Generator
) -> pd.DataFrame:
    """A random handful of real flights from one part of engine life, from at least 2 engines."""
    part = pool[(pool["life_position"] >= life[0]) & (pool["life_position"] < life[1])]
    for _ in range(20):
        picked = part.sample(n=min(size, len(part)), random_state=int(rng.integers(1_000_000)))
        if picked["engine"].nunique() >= 2:
            return picked
    raise RuntimeError("Could not draw a handful from at least 2 engines")


def measure_stage(
    flights: pd.DataFrame, i: int, stage: str, rng: np.random.Generator
) -> list[dict]:
    """For each handful size and part of life: how often is this stage told apart from normal noise?"""
    known = flights[flights["stage"].isin(visibility.STAGES[:i])]
    new = flights[flights["stage"] == stage]
    engines = known["engine"].unique()
    n_fresh = max(2, round(len(engines) * FRESH_SHARE))
    rows = []
    for life_name, life in LIFE_PARTS.items():
        for size in HANDFUL_SIZES:
            signal, noise = [], []
            for _ in range(N_REPEATS):
                fresh = set(rng.choice(engines, size=n_fresh, replace=False))
                reference = known[~known["engine"].isin(fresh)]
                reference = reference.sample(
                    n=min(MAX_REFERENCE, len(reference)), random_state=int(rng.integers(1_000_000))
                )
                fresh_known = known[known["engine"].isin(fresh)]
                signal.append(visibility.classifier_auc(reference, handful(new, size, life, rng)))
                noise.append(
                    visibility.classifier_auc(reference, handful(fresh_known, size, life, rng))
                )
            limit = float(np.quantile(noise, 0.95))
            rows.append(
                {
                    "stage": stage,
                    "life_part": life_name,
                    "flights": size,
                    "signal_median": float(np.median(signal)),
                    "noise_high": limit,
                    "detected_share": float(np.mean(np.array(signal) > limit)),
                }
            )
    return rows


def main() -> None:
    """Run the spoonful test for every stage, save the results and print a summary."""
    flights = load()
    rng = np.random.default_rng(SEED)
    rows = []
    for i, stage in enumerate(visibility.STAGES[1:], start=1):
        print(f"Measuring {stage} ...")
        rows.extend(measure_stage(flights, i, stage, rng))

    table = pd.DataFrame(rows)
    table.to_csv(OUT_FILE, index=False, float_format="%.3f")
    pd.set_option("display.width", 200)
    print("\n" + table.round(3).to_string(index=False))

    enough = (
        table[table["detected_share"] >= 0.9]
        .groupby(["stage", "life_part"])["flights"]
        .min()
        .unstack()
    )
    print("\nSmallest handful noticed at least 9 times out of 10 (empty = not even with 80):")
    print(enough.reindex(visibility.STAGES[1:]).to_string())
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
