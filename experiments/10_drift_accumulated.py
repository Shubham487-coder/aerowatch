"""Drift study, part 3d-2: does a growing pile of flights make the quiet stages visible?

The alarm compares all flights received since the last model change with the known world.
Engines of a stage fly side by side, so the pile holds every engine's early flights first.
Only real flights from the 9 NASA files are used.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _borrow(name: str, filename: str):
    """Load another experiment script so its definitions live in one place only."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


visibility = _borrow("visibility", "08_drift_visibility.py")
sample_size = _borrow("sample_size", "09_drift_sample_size.py")

OUT_FILE = Path("docs/data/drift_accumulated.csv")
STAGES_TO_TEST = ["drift3_HPC", "drift4_LPC+HPC", "drift6_all_parts"]
PILE_SIZES = [40, 80, 160, 320]
N_REPEATS = 30
FRESH_SHARE = 0.3
MAX_REFERENCE = 600
SEED = 11


def arrival_pile(new: pd.DataFrame, size: int) -> pd.DataFrame:
    """The first `size` flights to arrive when all engines of the stage fly side by side."""
    ordered = new.sort_values(["engine", "life_position"])
    ordered = ordered.assign(turn=ordered.groupby("engine").cumcount())
    return ordered.sort_values(["turn", "engine"]).head(size)


def matching_noise_pile(
    fresh_known: pd.DataFrame, size: int, max_position: float, rng: np.random.Generator
) -> pd.DataFrame:
    """The same number of flights from known engines, from the same part of life as the pile."""
    part = fresh_known[fresh_known["life_position"] <= max_position]
    return part.sample(n=min(size, len(part)), random_state=int(rng.integers(1_000_000)))


def measure_stage(flights: pd.DataFrame, stage: str, rng: np.random.Generator) -> list[dict]:
    """For each pile size: how often is the growing pile told apart from normal noise?"""
    i = visibility.STAGES.index(stage)
    known = flights[flights["stage"].isin(visibility.STAGES[:i])]
    new = flights[flights["stage"] == stage]
    engines = known["engine"].unique()
    n_fresh = max(2, round(len(engines) * FRESH_SHARE))
    rows = []
    for size in PILE_SIZES:
        pile = arrival_pile(new, size)
        max_position = float(pile["life_position"].max())
        signal, noise = [], []
        for _ in range(N_REPEATS):
            fresh = set(rng.choice(engines, size=n_fresh, replace=False))
            reference = known[~known["engine"].isin(fresh)]
            reference = reference.sample(
                n=min(MAX_REFERENCE, len(reference)), random_state=int(rng.integers(1_000_000))
            )
            signal.append(visibility.classifier_auc(reference, pile))
            noise_pile = matching_noise_pile(
                known[known["engine"].isin(fresh)], size, max_position, rng
            )
            noise.append(visibility.classifier_auc(reference, noise_pile))
        limit = float(np.quantile(noise, 0.95))
        rows.append(
            {
                "stage": stage,
                "pile_flights": len(pile),
                "life_reached": max_position,
                "signal_median": float(np.median(signal)),
                "noise_high": limit,
                "detected_share": float(np.mean(np.array(signal) > limit)),
            }
        )
    return rows


def main() -> None:
    """Run the growing-pile test for the three weak stages, save and print the results."""
    flights = sample_size.load()
    rng = np.random.default_rng(SEED)
    rows = []
    for stage in STAGES_TO_TEST:
        print(f"Measuring {stage} ...")
        rows.extend(measure_stage(flights, stage, rng))

    table = pd.DataFrame(rows)
    table.to_csv(OUT_FILE, index=False, float_format="%.3f")
    pd.set_option("display.width", 200)
    print("\n" + table.round(3).to_string(index=False))
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
