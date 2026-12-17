"""Experiment 13: choose the healthy-engine model (Phase 2, piece 2).

Part 1: for every engine, how many flights are healthy (health_state = 1) before wear begins?
We will train the healthy-engine model on health_state = 1 flights of finished engines,
so this label must be checked first, and we need to know how many healthy flights exist.
health_state is never an input when predicting for an engine that is still flying.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from aerowatch.data.load import load_file

RAW_DIR = Path("data/raw")
SCHEDULE_FILE = Path("data/schedule.csv")
OUT_HEALTHY = Path("docs/data/healthy_phase.csv")
OUT_WEAR = Path("docs/data/healthy_model_wear_test.csv")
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
KEEP_EVERY = 10
OUT_CHOICE = Path("docs/data/healthy_model_choice.csv")


def load_healthy_start_seconds(schedule: pd.DataFrame) -> pd.DataFrame:
    """Every 10th second of the healthy flights of the 12 start-stage training engines.

    group = "learn" for the 8 engines version 1 knows, "check" for the 4 quiet-start engines.
    """
    start = schedule[(schedule["stage"] == "start") & (schedule["split"] == "dev")]
    engines = start[["file", "unit", "role"]].drop_duplicates()
    if len(engines) != 12:
        raise ValueError(f"expected 12 start training engines, found {len(engines)}")
    parts = []
    for name in engines["file"].unique():
        table = load_file(RAW_DIR / f"N-CMAPSS_{name}.h5", "dev", keep_every=KEEP_EVERY)
        table = table[table["health_state"] == 1]
        parts.append(table.merge(engines, on=["file", "unit"]))
    seconds = pd.concat(parts, ignore_index=True)
    seconds["group"] = np.where(seconds["role"] == "initial_training", "learn", "check")
    return seconds


def make_model(kind: str):
    """simple = smooth curve fit; boosting = many small decision trees, one per sensor."""
    if kind == "simple":
        return make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), Ridge(alpha=1.0))
    if kind == "boosting":
        return MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=200, random_state=0))
    raise ValueError(f"unknown model kind: {kind}")


def flight_means(data: pd.DataFrame) -> pd.DataFrame:
    """One row per flight: the flight's average of every condition and sensor column."""
    return data.groupby(["file", "unit", "cycle", "group"], as_index=False)[
        CONDITIONS + SENSORS
    ].mean()


def check_residuals(seconds: pd.DataFrame, level: str, kind: str) -> tuple[pd.DataFrame, float]:
    """Learn on the learn group; return one row per check flight with its average residuals,
    and the learning time in seconds."""
    data = seconds if level == "second" else flight_means(seconds)
    learn = data[data["group"] == "learn"]
    check = data[data["group"] == "check"].copy()

    model = make_model(kind)
    started = time.perf_counter()
    model.fit(learn[CONDITIONS], learn[SENSORS])
    learn_time = time.perf_counter() - started

    check[SENSORS] = check[SENSORS].to_numpy() - model.predict(check[CONDITIONS])
    return flight_means(check), learn_time


BIAS_LIMIT = 0.2  # proof test 1: average residual below 20% of normal flight-to-flight spread
ROUTE_SIZE_LIMIT = 0.05  # proof test 2: route-linked part below 5% of normal spread
# (first version used the raw correlation; it ignored size and favoured a model that left
#  30% of the flight effect, so it was replaced. Final line: set against wear size, test 3.)


def score(residuals: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Proof tests 1 and 2 for every sensor, on the check flights.

    residuals: one row per check flight (average residuals); raw: the same flights' raw averages.
    """
    rows = []
    for sensor in SENSORS:
        spread = raw[sensor].std()  # the yardstick: normal flight-to-flight spread
        res = residuals[sensor]
        route_link = max(abs(np.corrcoef(res, residuals[c])[0, 1]) for c in CONDITIONS)
        leftover = res.std() / spread
        rows.append(
            {
                "sensor": sensor,
                "bias": abs(res.mean()) / spread,
                "leftover": leftover,
                "route_link": route_link,
                "route_size": leftover * route_link,
            }  # size of the part still tied to the flight
        )
    out = pd.DataFrame(rows)
    out["passes"] = (out["bias"] < BIAS_LIMIT) & (out["route_size"] < ROUTE_SIZE_LIMIT)
    return out


def part2() -> None:
    schedule = pd.read_csv(SCHEDULE_FILE)
    seconds = load_healthy_start_seconds(schedule)
    flights = flight_means(seconds)
    raw = flights[flights["group"] == "check"]

    print("\ndata per group (healthy flights only, every 10th second):")
    for group, part in flights.groupby("group"):
        engines = len(part[["file", "unit"]].drop_duplicates())
        n_seconds = int((seconds["group"] == group).sum())
        print(f"  {group}: {engines} engines, {len(part)} flights, {n_seconds} seconds")

    results = []
    for level in ("second", "flight"):
        for kind in ("simple", "boosting"):
            print(f"running option: {level} + {kind}")
            residuals, learn_time = check_residuals(seconds, level, kind)
            scores = score(residuals, raw)
            scores.insert(0, "kind", kind)
            scores.insert(0, "level", level)
            scores["learn_time_s"] = round(learn_time, 1)
            results.append(scores)
    table = pd.concat(results, ignore_index=True)
    OUT_CHOICE.parent.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(OUT_CHOICE, index=False)

    summary = table.groupby(["level", "kind"]).agg(
        sensors_passing=("passes", "sum"),
        worst_bias=("bias", "max"),
        median_leftover=("leftover", "median"),
        worst_route_size=("route_size", "max"),
        learn_time_s=("learn_time_s", "first"),
    )
    print("\nsummary per option:")
    print(summary.round(3))
    print("\nfailing sensors:")
    failing = table[~table["passes"]]
    print("none" if failing.empty else failing.round(3).to_string(index=False))


def healthy_phase(path: Path, split: str) -> pd.DataFrame:
    """One row per engine: flights flown and how many of the first ones are healthy."""
    table = load_file(path, split, keep_every=100)  # a few seconds per flight are enough here
    per_flight = (
        table.groupby(["file", "unit", "cycle"])["health_state"].agg(["min", "max"]).reset_index()
    )
    if (per_flight["min"] != per_flight["max"]).any():
        raise ValueError(f"{path.name} {split}: health_state changes inside a flight")

    rows = []
    for (file, unit), engine in per_flight.groupby(["file", "unit"]):
        healthy = engine.sort_values("cycle")["min"].to_numpy() == 1
        n_healthy = int(healthy.sum())
        if not healthy[:n_healthy].all():
            raise ValueError(f"{file}/{unit}: healthy flights are not all at the start of life")
        rows.append(
            {
                "file": file,
                "unit": unit,
                "split": split,
                "flights": len(healthy),
                "healthy_flights": n_healthy,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    schedule = pd.read_csv(SCHEDULE_FILE)
    parts = []
    for name in schedule["file"].unique():
        path = RAW_DIR / f"N-CMAPSS_{name}.h5"
        for split in ("dev", "test"):
            print(f"reading {path.name} ({split})")
            parts.append(healthy_phase(path, split))
    result = pd.concat(parts, ignore_index=True)
    result["healthy_share"] = (result["healthy_flights"] / result["flights"]).round(3)
    OUT_HEALTHY.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_HEALTHY, index=False)

    print(f"\n{len(result)} engines checked (expected 99); both label checks passed")
    print("\nhealthy flights and healthy share of life, per split:")
    print(
        result.groupby("split")[["healthy_flights", "healthy_share"]].agg(["min", "median", "max"])
    )
    print("\nengines with the fewest healthy flights:")
    print(result.nsmallest(5, "healthy_flights").to_string(index=False))

    first = schedule.loc[schedule["role"] == "initial_training", ["file", "unit"]].drop_duplicates()
    v1 = result.merge(first, on=["file", "unit"])
    print(
        f"\nversion 1 learns from {len(v1)} engines, {v1['healthy_flights'].sum()} healthy flights:"
    )
    print(v1.to_string(index=False))


def load_wear_test_seconds(schedule: pd.DataFrame) -> pd.DataFrame:
    """Every 10th second for the wear test (part 3).

    learn: healthy flights only of the 8 version-1 engines (the healthy-engine model learns here).
    check: ALL flights (healthy and worn) of the 4 quiet-start engines, with the true health
    values (T) attached for grading only.
    """
    start = schedule[(schedule["stage"] == "start") & (schedule["split"] == "dev")]
    engines = start[["file", "unit", "role"]].drop_duplicates()
    if len(engines) != 12:
        raise ValueError(f"expected 12 start training engines, found {len(engines)}")
    parts = []
    for name in engines["file"].unique():
        table = load_file(
            RAW_DIR / f"N-CMAPSS_{name}.h5", "dev", include_health=True, keep_every=KEEP_EVERY
        )
        table = table.merge(engines, on=["file", "unit"])
        is_learn = table["role"] == "initial_training"
        table = table[~is_learn | (table["health_state"] == 1)]  # learn engines: healthy only
        parts.append(table)
    seconds = pd.concat(parts, ignore_index=True)
    seconds["group"] = np.where(seconds["role"] == "initial_training", "learn", "check")
    return seconds


def wear_scores(flights: pd.DataFrame) -> pd.DataFrame:
    """Leave one engine out: study 3 check engines, answer for the 4th; repeat for all 4.

    flights: one row per check flight with the 14 signal columns (residuals or raw sensors),
    'worn' (0 = healthy, 1 = worn) and 'true_wear' (answer key, for grading only).
    """
    flights = flights.copy()
    flights["engine"] = flights["file"] + "/" + flights["unit"].astype(str)
    life = flights.groupby("engine")["cycle"].transform("max")
    flights["late"] = flights["cycle"] > life * 2 / 3

    rows = []
    for engine in flights["engine"].unique():
        study = flights[flights["engine"] != engine]
        test = flights[flights["engine"] == engine]
        helper = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        helper.fit(study[SENSORS], study["worn"])
        wear_signal = helper.decision_function(test[SENSORS])

        clear = ((test["worn"] == 0) | test["late"]).to_numpy()
        rows.append(
            {
                "engine": engine,
                "auc_all": roc_auc_score(test["worn"], wear_signal),
                "auc_clear": roc_auc_score(test["worn"].to_numpy()[clear], wear_signal[clear]),
                "wear_link": spearmanr(wear_signal, test["true_wear"])[0],
            }
        )
    return pd.DataFrame(rows)


def part3() -> None:
    schedule = pd.read_csv(SCHEDULE_FILE)
    seconds = load_wear_test_seconds(schedule)
    health = [c for c in seconds.columns if c.endswith("_mod")]

    # answer key per check flight: worn (0/1) and true wear since the engine's first flight
    check = seconds[seconds["group"] == "check"]
    labels = check.groupby(["file", "unit", "cycle"], as_index=False).agg(
        health_state=("health_state", "first"), **{c: (c, "mean") for c in health}
    )
    first = labels.groupby(["file", "unit"])[health].transform("first")
    labels["true_wear"] = (labels[health] - first).abs().sum(axis=1)
    labels["worn"] = 1 - labels["health_state"]
    labels = labels[["file", "unit", "cycle", "worn", "true_wear"]]
    print(f"\ncheck flights: {len(labels)}, of which worn: {int(labels['worn'].sum())}")

    contestants = {"raw sensors (no model)": flight_means(seconds)}
    for level in ("second", "flight"):
        for kind in ("simple", "boosting"):
            print(f"computing residuals: {level} + {kind}")
            contestants[f"{level} + {kind}"] = check_residuals(seconds, level, kind)[0]

    results = []
    for name, flights in contestants.items():
        flights = flights[flights["group"] == "check"].merge(labels, on=["file", "unit", "cycle"])
        scores = wear_scores(flights)
        scores.insert(0, "option", name)
        results.append(scores)
    table = pd.concat(results, ignore_index=True)
    OUT_WEAR.parent.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(OUT_WEAR, index=False)

    print("\nper engine:")
    print(table.round(3).to_string(index=False))
    print("\nsummary (mean and worst engine):")
    print(
        table.groupby("option", sort=False)[["auc_all", "auc_clear", "wear_link"]]
        .agg(["mean", "min"])
        .round(3)
    )


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "part1"
    {"part1": main, "part2": part2, "part3": part3}[part]()
