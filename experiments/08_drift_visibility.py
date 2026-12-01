"""Drift study, part 3b: is each drift stage visible in the data?

For every stage, the flights of the new engines are compared with the flights of all engines
the model already knows, using several methods side by side. Each method also gets a
'normal noise' level: two random halves of the known engines compared with each other.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

FLIGHTS_FILE = Path("data/processed/flights.parquet")
UNITS_FILE = Path("docs/data/units.csv")
LABELS_FILE = Path("docs/data/engine_failure_types.csv")
OUT_FILE = Path("docs/data/drift_visibility.csv")

# Only the 18 real measurements (4 flight conditions + 14 sensors), never virtual sensors or T
MEASUREMENTS = [
    "alt",
    "Mach",
    "TRA",
    "T2",
    "T24",
    "T30",
    "T48",
    "T50",
    "P15",
    "P2",
    "P21",
    "P24",
    "Ps30",
    "P40",
    "P50",
    "Nf",
    "Nc",
    "Wf",
]
FEATURES = [f"{m}_{s}" for m in MEASUREMENTS for s in ["mean", "std", "min", "max"]]

TURBINE = {"HPT", "HPT+LPT", "LPT"}
STAGES = [
    "start",
    "drift1_medium",
    "drift2_short",
    "drift3_HPC",
    "drift4_LPC+HPC",
    "drift5_fan",
    "drift6_all_parts",
]
EXPECTED_ENGINES = {
    "start": 12,
    "drift1_medium": 8,
    "drift2_short": 7,
    "drift3_HPC": 6,
    "drift4_LPC+HPC": 6,
    "drift5_fan": 6,
    "drift6_all_parts": 15,
}

N_CONTROL = 20  # how many random half-splits are used to measure the normal noise level
N_BINS = 10
SEED = 42
THRESHOLDS = {"psi": 0.25, "js": 0.1, "wasserstein": 0.1, "ks_pvalue": 0.05}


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


def load_flights() -> pd.DataFrame:
    """Training-engine flights with their 72 real columns, each flight tagged with engine and stage."""
    flights = pd.read_parquet(FLIGHTS_FILE)
    missing = [c for c in FEATURES if c not in flights.columns]
    if missing or len(FEATURES) != 72:
        raise ValueError(f"Expected 72 real columns; missing: {missing}")

    keys = ["file", "split", "unit"]
    engines = pd.read_csv(UNITS_FILE)[[*keys, "flight_class"]].merge(
        pd.read_csv(LABELS_FILE)[[*keys, "failure_type"]], on=keys
    )
    engines = engines[engines["split"] == "dev"].copy()
    engines["stage"] = [
        stage_of(f, c)
        for f, c in zip(engines["failure_type"], engines["flight_class"], strict=True)
    ]
    counts = engines["stage"].value_counts().to_dict()
    if counts != EXPECTED_ENGINES:
        raise ValueError(f"Engines per stage differ from the plan: {counts}")
    engines["engine"] = engines["file"] + "/" + engines["unit"].astype(str)

    flights = flights.merge(engines[[*keys, "engine", "stage"]], on=keys, how="inner")
    if len(flights) != 4535:
        raise ValueError(f"Expected 4,535 training flights, found {len(flights)}")
    return flights[["engine", "stage", "flight_class", *FEATURES]]


def psi_and_js(known: np.ndarray, new: np.ndarray) -> tuple[float, float]:
    """PSI and Jensen-Shannon distance, using buckets cut from the known data."""
    edges = np.unique(np.quantile(known, np.linspace(0, 1, N_BINS + 1)))
    if len(edges) < 3:
        return 0.0, 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.clip(np.histogram(known, edges)[0] / len(known), 1e-6, None)
    q = np.clip(np.histogram(new, edges)[0] / len(new), 1e-6, None)
    psi = float(np.sum((q - p) * np.log(q / p)))
    return psi, float(jensenshannon(p, q, base=2))


def per_feature_shares(known: pd.DataFrame, new: pd.DataFrame) -> dict[str, float]:
    """For each method: the share of the 72 columns that shifted clearly."""
    flags: dict[str, list[bool]] = {name: [] for name in THRESHOLDS}
    for col in FEATURES:
        k, n = known[col].to_numpy(), new[col].to_numpy()
        psi, js = psi_and_js(k, n)
        spread = k.std() or 1.0
        flags["psi"].append(psi > THRESHOLDS["psi"])
        flags["js"].append(js > THRESHOLDS["js"])
        flags["wasserstein"].append(
            wasserstein_distance(k / spread, n / spread) > THRESHOLDS["wasserstein"]
        )
        flags["ks_pvalue"].append(ks_2samp(k, n).pvalue < THRESHOLDS["ks_pvalue"])
    return {name: float(np.mean(values)) for name, values in flags.items()}


def classifier_auc(known: pd.DataFrame, new: pd.DataFrame) -> float:
    """How well a model can tell known flights from new ones, tested on engines it never saw.

    0.5 = no better than guessing (looks the same); 1.0 = always right (clearly different).
    """
    data = pd.concat([known, new], ignore_index=True)
    target = np.r_[np.zeros(len(known)), np.ones(len(new))]
    n_splits = min(5, new["engine"].nunique(), known["engine"].nunique())
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    scores = np.zeros(len(data))
    for train, test in folds.split(data, target, groups=data["engine"]):
        model = HistGradientBoostingClassifier(random_state=SEED)
        model.fit(data.iloc[train][FEATURES], target[train])
        scores[test] = model.predict_proba(data.iloc[test][FEATURES])[:, 1]
    return float(roc_auc_score(target, scores))


def compare(known: pd.DataFrame, new: pd.DataFrame) -> dict[str, float]:
    """All five methods for one comparison."""
    result = per_feature_shares(known, new)
    result["classifier_auc"] = classifier_auc(known, new)
    return result


def noise_level(known: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Compare two random halves of the known engines, many times: how different is 'the same'?"""
    engines = known["engine"].unique()
    rows = []
    for _ in range(N_CONTROL):
        half = set(rng.choice(engines, size=len(engines) // 2, replace=False))
        in_half = known["engine"].isin(half)
        rows.append(compare(known[in_half], known[~in_half]))
    return pd.DataFrame(rows)


def match_flight_mix(
    known: pd.DataFrame, new: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame | None:
    """Redraw the known flights so their mix of flight types equals the new group's mix.

    Returns None when the new group has a flight type the known group lacks:
    then the flight type itself is the change, and there is nothing to match.
    """
    new_share = new["flight_class"].value_counts(normalize=True)
    known_share = known["flight_class"].value_counts(normalize=True)
    if not set(new_share.index) <= set(known_share.index):
        return None
    weight = known["flight_class"].map(new_share / known_share).fillna(0.0).to_numpy()
    picks = rng.choice(len(known), size=len(known), replace=True, p=weight / weight.sum())
    return known.iloc[picks]


def main() -> None:
    """Measure every stage against everything known before it, plainly and with the same flight mix."""
    flights = load_flights()
    rng = np.random.default_rng(SEED)
    rows = []
    for i, stage in enumerate(STAGES[1:], start=1):
        print(f"Measuring {stage} ...")
        known = flights[flights["stage"].isin(STAGES[:i])]
        new = flights[flights["stage"] == stage]
        noise = noise_level(known, rng)

        comparisons = {"plain": known}
        matched = match_flight_mix(known, new, rng)
        if matched is not None:
            comparisons["same_flight_mix"] = matched

        for name, reference in comparisons.items():
            for method, value in compare(reference, new).items():
                limit = noise[method].quantile(0.95)
                rows.append(
                    {
                        "stage": stage,
                        "comparison": name,
                        "method": method,
                        "value": value,
                        "noise_typical": noise[method].mean(),
                        "noise_high": limit,
                        "visible": value > limit,
                    }
                )

    table = pd.DataFrame(rows)
    table.to_csv(OUT_FILE, index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    shown = table[table["method"].isin(["classifier_auc", "psi"])]
    print("\n" + shown.round(3).to_string(index=False))
    print(f"\nFull table (all five methods) saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
