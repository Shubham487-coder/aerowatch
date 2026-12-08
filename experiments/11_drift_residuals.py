"""Drift study, part 3d-3: do residuals (actual minus healthy-expected) make failure-type stages visible?

A healthy-engine model learns, from the early flights of known engines, what each sensor should show
for the current flight conditions. Residual = actual - expected. The growing-pile test of script 10
is repeated on these residuals. Only real flights from the 9 NASA files are used, and the order of
flights inside each engine is never changed.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def _borrow(name: str, filename: str):
    """Load another experiment script so its definitions live in one place only."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


visibility = _borrow("visibility", "08_drift_visibility.py")
sample_size = _borrow("sample_size", "09_drift_sample_size.py")
accumulated = _borrow("accumulated", "10_drift_accumulated.py")

OUT_FILE = Path("docs/data/drift_residuals.csv")
STAGES_TO_TEST = ["drift3_HPC", "drift4_LPC+HPC", "drift5_fan", "drift6_all_parts"]
PILE_SIZES = [80, 160, 320]
N_REPEATS = 20
FRESH_SHARE = 0.3
MAX_REFERENCE = 600
HEALTHY_PART = 0.2  # the first 20% of each known engine's life counts as "healthy"
SEED = 13

CONDITIONS = ["alt", "Mach", "TRA", "T2"]
SENSORS = [m for m in visibility.MEASUREMENTS if m not in CONDITIONS]
STATS = ["mean", "std", "min", "max"]
CONDITION_COLS = [f"{m}_{s}" for m in CONDITIONS for s in STATS]
SENSOR_COLS = [f"{m}_{s}" for m in SENSORS for s in STATS]
RESIDUAL_COLS = [f"res_{c}" for c in SENSOR_COLS]


def fit_healthy_model(known: pd.DataFrame):
    """Learn what each sensor summary should be for given flight conditions, from early (healthy) flights."""
    healthy = known[known["life_position"] < HEALTHY_PART]
    model = make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), Ridge(alpha=1.0))
    model.fit(healthy[CONDITION_COLS], healthy[SENSOR_COLS])
    return model


def add_residuals(flights: pd.DataFrame, model) -> pd.DataFrame:
    """Residual = actual sensor summary minus what a healthy engine would show in these conditions."""
    residuals = flights[SENSOR_COLS].to_numpy() - model.predict(flights[CONDITION_COLS])
    out = flights[["engine", "life_position"]].copy()
    out[RESIDUAL_COLS] = residuals
    return out


def residuals_out_of_engine(base: pd.DataFrame) -> pd.DataFrame:
    """Residuals of known engines, each predicted by a model that never saw that engine (fair vs. new ones)."""
    parts = []
    folds = GroupKFold(n_splits=min(5, base["engine"].nunique()))
    for train, test in folds.split(base, groups=base["engine"]):
        model = fit_healthy_model(base.iloc[train])
        parts.append(add_residuals(base.iloc[test], model))
    return pd.concat(parts)


def auc(reference: pd.DataFrame, pile: pd.DataFrame, columns: list[str]) -> float:
    """How well a model tells the pile from the reference, tested on engines it never saw."""
    data = pd.concat([reference, pile], ignore_index=True)
    target = np.r_[np.zeros(len(reference)), np.ones(len(pile))]
    n_splits = min(5, pile["engine"].nunique(), reference["engine"].nunique())
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    scores = np.zeros(len(data))
    for train, test in folds.split(data, target, groups=data["engine"]):
        model = HistGradientBoostingClassifier(random_state=SEED)
        model.fit(data.iloc[train][columns], target[train])
        scores[test] = model.predict_proba(data.iloc[test][columns])[:, 1]
    return float(roc_auc_score(target, scores))


def measure_stage(flights: pd.DataFrame, stage: str, rng: np.random.Generator) -> list[dict]:
    """Growing-pile test on residuals for one stage, against normal noise."""
    i = visibility.STAGES.index(stage)
    known = flights[flights["stage"].isin(visibility.STAGES[:i])]
    new = flights[flights["stage"] == stage]
    engines = known["engine"].unique()
    n_fresh = max(2, round(len(engines) * FRESH_SHARE))
    rows = []
    for size in PILE_SIZES:
        pile = accumulated.arrival_pile(new, size)
        max_position = float(pile["life_position"].max())
        signal, noise = [], []
        for _ in range(N_REPEATS):
            fresh = set(rng.choice(engines, size=n_fresh, replace=False))
            base = known[~known["engine"].isin(fresh)]
            model = fit_healthy_model(base)
            reference = residuals_out_of_engine(base)
            reference = reference.sample(
                n=min(MAX_REFERENCE, len(reference)), random_state=int(rng.integers(1_000_000))
            )
            noise_pile = accumulated.matching_noise_pile(
                known[known["engine"].isin(fresh)], size, max_position, rng
            )
            signal.append(auc(reference, add_residuals(pile, model), RESIDUAL_COLS))
            noise.append(auc(reference, add_residuals(noise_pile, model), RESIDUAL_COLS))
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
    """Run the residual test, put the raw-number results of script 10 beside it, save and print."""
    flights = sample_size.load()
    rng = np.random.default_rng(SEED)
    rows = []
    for stage in STAGES_TO_TEST:
        print(f"Measuring {stage} ...")
        rows.extend(measure_stage(flights, stage, rng))

    table = pd.DataFrame(rows)
    if accumulated.OUT_FILE.exists():
        raw = pd.read_csv(accumulated.OUT_FILE)[["stage", "pile_flights", "detected_share"]]
        table = table.merge(
            raw.rename(columns={"detected_share": "raw_detected_share"}),
            on=["stage", "pile_flights"],
            how="left",
        )
    table.to_csv(OUT_FILE, index=False, float_format="%.3f")
    pd.set_option("display.width", 200)
    print("\n" + table.round(3).to_string(index=False))
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
