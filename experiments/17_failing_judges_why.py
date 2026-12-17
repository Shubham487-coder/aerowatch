"""Experiment 17: why do 3 judge engines fail? Look only, change nothing.

Part B (experiment 14) failed on 3 judge engines: DS06/7, DS08a-009/12, DS08c-008/7.
Plain facts (experiment 16) did not explain it. Two looks, with the frozen Part B design:
1. wear mix: which engine parts carry the wear at the end of life (from the answer key),
   for every engine of the two stages, training and judge.
2. thermometer: do each judge engine's residuals, on their own, follow its true wear?
"""

from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from aerowatch.data.load import load_file

RAW_DIR = Path("data/raw")
SCHEDULE_FILE = Path("data/schedule.csv")
KEEP_EVERY = 10
STAGES = {"drift4_LPC+HPC": 5, "drift6_all_parts": 7}  # version used in Part B
FAILING = ["DS06/7", "DS08a-009/12", "DS08c-008/7"]
PARTS = ["fan", "LPC", "HPC", "HPT", "LPT"]
FOLLOW_LINE = 0.8
CONDITIONS = ["alt", "Mach", "TRA", "T2"]
SENSORS = [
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


def known_engines_per_version(schedule: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Version 1 knows the 8 initial engines; each next version adds the next training stage."""
    train = schedule[schedule["split"] == "dev"]
    engines = train.groupby(["file", "unit"], as_index=False).agg(
        stage=("stage", "first"), role=("role", "first"), first_day=("day", "min")
    )
    stage_order = engines.groupby("stage")["first_day"].min().sort_values().index.tolist()
    versions = {1: engines[engines["role"] == "initial_training"]}
    for version in range(2, len(stage_order) + 1):
        versions[version] = engines[engines["stage"].isin(stage_order[:version])]
    return versions


def load(engines: pd.DataFrame, split: str) -> pd.DataFrame:
    """Every 10th second of the given engines, with true health values and an engine id."""
    parts = []
    for name in engines["file"].unique():
        print(f"reading N-CMAPSS_{name}.h5 ({split})")
        table = load_file(
            RAW_DIR / f"N-CMAPSS_{name}.h5", split, include_health=True, keep_every=KEEP_EVERY
        )
        parts.append(table.merge(engines[["file", "unit"]], on=["file", "unit"]))
    seconds = pd.concat(parts, ignore_index=True)
    seconds["engine"] = seconds["file"] + "/" + seconds["unit"].astype(str)
    return seconds


def wear_mix(seconds: pd.DataFrame) -> pd.DataFrame:
    """Share of each engine part in the engine's total wear at its last flight (answer key)."""
    health = [c for c in seconds.columns if c.endswith("_mod")]
    flights = seconds.groupby(["engine", "cycle"])[health].mean()
    change = (flights.groupby("engine").last() - flights.groupby("engine").first()).abs()
    mix = pd.DataFrame({p: change[[f"{p}_eff_mod", f"{p}_flow_mod"]].sum(axis=1) for p in PARTS})
    return mix.div(mix.sum(axis=1), axis=0)


def true_wear(seconds: pd.DataFrame) -> pd.DataFrame:
    """One row per flight: true wear since the engine's first flight (answer key)."""
    health = [c for c in seconds.columns if c.endswith("_mod")]
    flights = seconds.groupby(["engine", "cycle"], as_index=False)[health].mean()
    first = flights.groupby("engine")[health].transform("first")
    flights["true_wear"] = (flights[health] - first).abs().sum(axis=1)
    return flights[["engine", "cycle", "true_wear"]]


def healthy_model():
    """Decision 003, as frozen for Part B."""
    return make_pipeline(
        StandardScaler(), PolynomialFeatures(degree=2), StandardScaler(), Ridge(alpha=1.0)
    )


def following(known: pd.DataFrame, judges: pd.DataFrame) -> pd.DataFrame:
    """Per judge engine: how many residuals follow true wear on their own, and T50's value."""
    healthy = known[known["health_state"] == 1]
    model = healthy_model().fit(healthy[CONDITIONS], healthy[SENSORS])
    res = judges[["engine", "cycle"]].copy()
    res[SENSORS] = judges[SENSORS].to_numpy() - model.predict(judges[CONDITIONS])
    res = res.groupby(["engine", "cycle"], as_index=False)[SENSORS].mean()
    res = res.merge(true_wear(judges), on=["engine", "cycle"])
    rows = []
    for engine, part in res.groupby("engine"):
        follow = {s: spearmanr(part[s], part["true_wear"])[0] for s in SENSORS}
        rows.append(
            {
                "engine": engine,
                "failing": engine in FAILING,
                "sensors_following": sum(abs(r) >= FOLLOW_LINE for r in follow.values()),
                "T50_follow": follow["T50"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    schedule = pd.read_csv(SCHEDULE_FILE)
    versions = known_engines_per_version(schedule)
    judges = (
        schedule[(schedule["split"] == "test") & schedule["stage"].isin(STAGES)]
        .groupby(["file", "unit"], as_index=False)
        .agg(stage=("stage", "first"))
    )
    dev = load(versions[max(versions)], "dev")
    test = load(judges, "test")
    dev_mix, test_mix = wear_mix(dev), wear_mix(test)

    for stage, version in STAGES.items():
        known = versions[version]
        known_ids = (known["file"] + "/" + known["unit"].astype(str)).tolist()
        stage_dev = known[known["stage"] == stage]
        stage_dev_ids = (stage_dev["file"] + "/" + stage_dev["unit"].astype(str)).tolist()
        stage_judges = judges[judges["stage"] == stage]
        judge_ids = (stage_judges["file"] + "/" + stage_judges["unit"].astype(str)).tolist()

        print(f"\n===== {stage} (version {version}) =====")
        print("\n1. wear mix (share of total wear per engine part):")
        mix = dev_mix.loc[stage_dev_ids].assign(group="training")
        mix = pd.concat([mix, test_mix.loc[judge_ids].assign(group="judge")])
        mix["failing"] = mix.index.isin(FAILING)
        print(mix.round(2).to_string())

        print("\n2. thermometer on the judge engines (residuals vs true wear, no reader):")
        result = following(dev[dev["engine"].isin(known_ids)], test[test["engine"].isin(judge_ids)])
        print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
