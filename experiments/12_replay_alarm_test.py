"""Replay test of the drift alarm over data/schedule.csv (study version of the Phase 7 alarm).

Only training engines feed the alarm and the retraining; judge engines never influence any decision.
Each week the alarm looks at the last WINDOW_WEEKS weeks of flights from training engines the current
model has not learned yet, computes residuals with the healthy-engine model, and asks a domain classifier
to tell fixed-size samples apart from known flights (raw numbers + residuals). The line is set once per
model period from normal noise. Above the line two weeks in a row = alarm. After an alarm: no more
ringing; wait until the training engines that caused it have finished (their true RUL is known), then
retrain + fair comparison + shadow (LOOP_WEEKS), then promote. Only real flights from the 9 NASA files.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def _borrow(name: str, filename: str):
    """Load another experiment script so its definitions live in one place only."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


visibility = _borrow("visibility", "08_drift_visibility.py")
residuals = _borrow("residuals", "11_drift_residuals.py")

SCHEDULE_FILE = Path("data/schedule.csv")
OUT_FILE = Path("docs/data/replay_alarm_test.csv")

HEALTHY_FLIGHTS = (
    15  # each known engine's first 15 flights count as healthy (a real airline knows flight counts)
)
LOOP_WEEKS = 3  # retrain + fair comparison + shadow
WINDOW_WEEKS = 4  # the alarm looks at the last 4 weeks
SAMPLE_SIZE = 100  # every comparison uses 100 flights, so scores and the line are comparable
N_SIGNAL = 5  # samples per weekly score (median taken)
N_NOISE = 20  # noise runs per model period, for the line
LINE_QUANTILE = 0.95  # the line: beaten by only 1 in 20 noise runs
FRESH_SHARE = 0.4
MAX_REFERENCE = 800
WEEKS_IN_A_ROW = 2
SEED = 21

RAW_COLS = visibility.FEATURES
CONDITION_COLS = residuals.CONDITION_COLS
SENSOR_COLS = residuals.SENSOR_COLS
RESIDUAL_COLS = residuals.RESIDUAL_COLS
ALL_COLS = RAW_COLS + RESIDUAL_COLS


def load() -> pd.DataFrame:
    """Every scheduled flight with its 72 real columns."""
    schedule = pd.read_csv(SCHEDULE_FILE)
    keys = ["file", "split", "unit", "cycle"]
    flights = pd.read_parquet(visibility.FLIGHTS_FILE, columns=[*keys, *RAW_COLS])
    data = schedule.merge(flights, on=keys, how="inner", validate="one_to_one")
    if len(data) != len(schedule):
        raise ValueError(f"{len(schedule) - len(data)} scheduled flights have no data")
    return data


def fit_healthy(known: pd.DataFrame):
    """What each sensor should show for given flight conditions, learned from early (healthy) flights."""
    healthy = known[known["cycle"] <= HEALTHY_FLIGHTS]
    model = make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), Ridge(alpha=1.0))
    model.fit(healthy[CONDITION_COLS], healthy[SENSOR_COLS])
    return model


def with_residuals(flights: pd.DataFrame, model) -> pd.DataFrame:
    """Raw numbers plus residuals (actual minus healthy-expected)."""
    out = flights[["engine", "stage", "week", *RAW_COLS]].copy()
    out[RESIDUAL_COLS] = flights[SENSOR_COLS].to_numpy() - model.predict(flights[CONDITION_COLS])
    return out


def known_view(known: pd.DataFrame):
    """Healthy model on all known flights, and residuals of known flights from models that never saw that engine."""
    model = fit_healthy(known)
    parts = []
    for train, test in GroupKFold(n_splits=5).split(known, groups=known["engine"]):
        parts.append(with_residuals(known.iloc[test], fit_healthy(known.iloc[train])))
    return model, pd.concat(parts)


def draw(pool: pd.DataFrame, size: int, rng: np.random.Generator) -> pd.DataFrame:
    """A random sample from at least 2 engines."""
    for _ in range(20):
        picked = pool.sample(n=min(size, len(pool)), random_state=int(rng.integers(1_000_000)))
        if picked["engine"].nunique() >= 2:
            return picked
    raise RuntimeError("Could not draw a sample from at least 2 engines")


def score(reference: pd.DataFrame, pile: pd.DataFrame, rng: np.random.Generator) -> float:
    """Median of several 'tell them apart' scores, each on a fixed-size sample of the pile."""
    values = [
        residuals.auc(draw(reference, MAX_REFERENCE, rng), draw(pile, SAMPLE_SIZE, rng), ALL_COLS)
        for _ in range(N_SIGNAL)
    ]
    return float(np.median(values))


def noise_line(reference: pd.DataFrame, rng: np.random.Generator) -> float:
    """The line for one model period: how high the score gets when known engines are compared with known engines."""
    engines = reference["engine"].unique()
    n_fresh = max(2, round(len(engines) * FRESH_SHARE))
    noise = []
    for _ in range(N_NOISE):
        fresh = set(rng.choice(engines, size=n_fresh, replace=False))
        base = reference[~reference["engine"].isin(fresh)]
        noise.append(score(base, reference[reference["engine"].isin(fresh)], rng))
    return float(np.quantile(noise, LINE_QUANTILE))


def main() -> None:
    """Walk through the calendar week by week, log the alarm, and summarise when it rang."""
    data = load()
    rng = np.random.default_rng(SEED)
    train = data[data["role"] == "replay_train"]
    last_week = train.groupby("engine")["week"].max()

    known_engines = set(data.loc[data["role"] == "initial_training", "engine"])
    model, reference = known_view(data[data["engine"].isin(known_engines)])
    line = noise_line(reference, rng)
    print(f"Line for the first model: {line:.3f}")

    state, streak, alarm_engines, retrain_week, promote_week = "watching", 0, set(), None, None
    alarms, promotions, log = [], [], []

    for week in range(1, int(train["week"].max()) + 1):
        flying = "+".join(sorted(train.loc[train["week"] == week, "stage"].unique())) or "-"

        if state == "waiting":
            if all(last_week[e] <= week for e in alarm_engines):
                state, retrain_week, promote_week = "loop", week, week + LOOP_WEEKS
                print(f"week {week:3d}  {flying:28s} answers complete: retrain, compare, shadow")
            else:
                print(f"week {week:3d}  {flying:28s} drift confirmed, waiting for answers")
            log.append({"week": week, "flying": flying, "status": state})
            continue

        if state == "loop":
            if week < promote_week:
                log.append({"week": week, "flying": flying, "status": "loop running"})
                print(f"week {week:3d}  {flying:28s} loop running")
                continue
            known_engines |= {e for e, w in last_week.items() if w <= retrain_week}
            model, reference = known_view(data[data["engine"].isin(known_engines)])
            line = noise_line(reference, rng)
            state, streak = "watching", 0
            promotions.append(week)
            print(
                f"  week {week}: new model promoted ({len(known_engines)} engines known); new line {line:.3f}"
            )

        window = train[
            (train["week"] > week - WINDOW_WEEKS)
            & (train["week"] <= week)
            & ~train["engine"].isin(known_engines)
        ]
        if len(window) < SAMPLE_SIZE or window["engine"].nunique() < 2:
            log.append({"week": week, "flying": flying, "status": "window too small"})
            print(f"week {week:3d}  {flying:28s} window too small ({len(window)})")
            continue

        signal = score(reference, with_residuals(window, model), rng)
        streak = streak + 1 if signal > line else 0
        status = "ALARM" if streak >= WEEKS_IN_A_ROW else ("above line" if streak else "quiet")
        log.append(
            {
                "week": week,
                "flying": flying,
                "window_flights": len(window),
                "signal": signal,
                "line": line,
                "status": status,
            }
        )
        print(
            f"week {week:3d}  {flying:28s} window {len(window):4d}  "
            f"score {signal:.3f}  line {line:.3f}  {status}"
        )
        if status == "ALARM":
            alarms.append({"week": week, "flying": flying})
            alarm_engines = set(window.loc[window["week"] == week, "engine"])
            state, streak = "waiting", 0

    pd.DataFrame(log).to_csv(OUT_FILE, index=False, float_format="%.3f")
    stage_weeks = (
        train.groupby("stage")["week"]
        .agg(["min", "max"])
        .reindex(visibility.STAGES)
        .rename(columns={"min": "first_week", "max": "last_week"})
    )
    stage_weeks["alarms"] = [
        ", ".join(
            str(a["week"])
            for a in alarms
            if row.first_week <= a["week"] <= row.last_week and stage in a["flying"]
        )
        or "-"
        for stage, row in stage_weeks.iterrows()
    ]
    print(
        "\nAlarms per stage (training engines only; start should have none, every drift exactly one):"
    )
    print(stage_weeks.to_string())
    print(f"\nPromotions in weeks: {promotions}")
    print(f"Total alarms: {len(alarms)} (goal: 6). Weekly log saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
