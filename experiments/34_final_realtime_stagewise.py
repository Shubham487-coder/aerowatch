"""Experiment 34: the final real-time run (experiment 31) with a calibration margin per life stage.

Second look at the judges, disclosed: experiment 31 showed ranges much wider than needed near the
end of life; experiment 33 developed a margin per predicted life stage on training engines only;
the pre-set rule there was corrected to "not worse than the current method" (disclosed in
decision record 006). Everything else as in experiment 31. Predictions whose best guess is above
60 flights are marked early_wear (shown as "early wear: more than about 60 flights left").
"""

import importlib.util
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from aerowatch.features.condition_norm import HealthyEngineModel


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


d = load("28_cnn_diagnosis.py")
r31 = load("31_final_realtime.py")
c33 = load("33_stagewise_calibration.py")

OUT_FILE = Path("docs/data/final_realtime_stagewise_predictions.csv")
EARLY_WEAR = 60
BINS = [0, 10, 20, 40, 60, 200]
LABELS = ["1-10 left", "11-20 left", "21-40 left", "41-60 left", "over 60 left"]


def predict(learn, rows, features, per_stage) -> pd.DataFrame:
    low, middle, high = c33.three_values(learn, rows, features).T
    margin = per_stage[np.digitize(middle, c33.STAGE_EDGES[1:-1])]
    return rows[["engine", "cycle"]].assign(
        low=low - margin, middle=middle, high=high + margin, early_wear=middle > EARLY_WEAR
    )


def by_left(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.assign(left=pd.cut(frame["rul"], bins=BINS, labels=LABELS, include_lowest=True))

    def describe(g: pd.DataFrame) -> pd.Series:
        error = g["middle"] - g["rul"]
        return pd.Series(
            {
                "flights": len(g),
                "rmse": np.sqrt(np.mean(error**2)),
                "typical_miss": np.median(np.abs(error)),
                "within_5": np.mean(np.abs(error) <= 5),
                "coverage": ((g["rul"] >= g["low"]) & (g["rul"] <= g["high"])).mean(),
                "width": (g["high"] - g["low"]).mean(),
                "early_wear_share": g["early_wear"].mean(),
            }
        )

    return frame.groupby("left", observed=True).apply(describe)


def main() -> None:
    moments = pd.read_parquet(r31.MOMENTS_FILE)
    moments["new_flight"] = (moments["t"] == 0).astype(np.float32)
    schedule = pd.read_csv(r31.SCHEDULE_FILE)
    flights = schedule[["engine", "cycle", "week", "split", "stage"]]
    engines = schedule.groupby("engine", as_index=False).agg(
        file=("file", "first"),
        unit=("unit", "first"),
        split=("split", "first"),
        stage=("stage", "first"),
        role=("role", "first"),
        first_week=("week", "min"),
        last_week=("week", "max"),
    )
    versions = r31.versions_from(engines)
    last_week = engines.set_index("engine")["last_week"]

    parts, full = [], None
    for version, known in versions.items():
        start, end = r31.PROMOTION_WEEK[version], r31.PROMOTION_WEEK.get(version + 1, 10_000)
        if version > 1 and any(last_week[e] >= start for e in known):
            raise ValueError(f"version {version}: an engine has not finished by week {start}")
        healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(known)])
        table = d.flight_table(healthy.residuals(moments), engines[["file", "unit", "engine"]])
        table = table.merge(flights, on=["engine", "cycle"])
        features = [c for c in table.columns if c not in [*d.NOT_INPUTS, "week", "split", "stage"]]
        learn = table[table["engine"].isin(known)]
        _, per_stage = c33.margins(learn, features)

        active = table[
            (table["week"] >= start) & (table["week"] < end) & ~table["engine"].isin(known)
        ]
        part = predict(learn, active, features, per_stage).merge(
            active[["engine", "cycle", "rul", "health_state", "split", "stage", "week"]],
            on=["engine", "cycle"],
        )
        part["version"] = version
        parts.append(part)
        print(
            f"version {version}: {len(known)} engines, margins per stage "
            f"{np.round(per_stage, 1).tolist()}, {len(part)} flights predicted"
        )
        if version == max(versions):
            judges = table[table["split"] == "test"]
            full = predict(learn, judges, features, per_stage)[["engine", "cycle", "middle"]]
            full = full.rename(columns={"middle": "full"})

    results = pd.concat(parts, ignore_index=True).merge(full, on=["engine", "cycle"], how="left")
    results = results.merge(engines[["engine", "file", "unit"]], on="engine")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.round(3).to_csv(OUT_FILE, index=False)

    judges = results[results["split"] == "test"]
    worn = judges[judges["health_state"] == 0]
    shown = worn[~worn["early_wear"]]
    print("\n=== judges, worn flights: all / with a number shown (not early wear) ===")
    for label, frame in (("all", judges), ("number shown", judges[~judges["early_wear"]])):
        print(
            label,
            {k: round(v, 2) if isinstance(v, float) else v for k, v in r31.scores(frame).items()},
        )

    print("\nby true flights left:")
    print(by_left(worn).round(2))

    print("\nper stage, real time vs full model (accuracy goal: real <= 1.2 x full):")
    rows = []
    for stage, part in judges.groupby("stage", sort=False):
        real, ideal = r31.scores(part), r31.scores(part, "full")
        rows.append(
            {
                "stage": stage,
                "rmse_worn": real["rmse_worn"],
                "full_rmse_worn": ideal["rmse_worn"],
                "goal_met": real["rmse_worn"] <= r31.GOAL_RATIO * ideal["rmse_worn"],
                "coverage": real["coverage_worn"],
                "width": real["width_worn"],
            }
        )
    per_stage_table = pd.DataFrame(rows)
    print(per_stage_table.round(2).to_string(index=False))

    watch = worn[[(f, u) in r31.WATCH for f, u in zip(worn["file"], worn["unit"], strict=True)]]
    print("\nthe 3 engines to watch:")
    print(watch.groupby("engine").apply(lambda g: pd.Series(r31.scores(g))).round(2))

    live = results[results["split"] == "dev"]
    print(
        "\ntraining engines while still flying:",
        {k: round(v, 2) if isinstance(v, float) else v for k, v in r31.scores(live).items()},
    )

    overall = r31.scores(judges)
    print(
        f"\ncoverage on judges {overall['coverage_worn']:.2f} -> "
        f"{'passes' if overall['coverage_worn'] >= r31.MIN_COVERAGE else 'fails'}; "
        f"accuracy goal met in {int(per_stage_table['goal_met'].sum())} of "
        f"{len(per_stage_table)} stages; {shown.shape[0]} of {worn.shape[0]} worn judge "
        f"flights show a number"
    )

    mlflow.set_tracking_uri(r31.TRACKING_URI)
    mlflow.set_experiment("rul-final-realtime")
    with mlflow.start_run(run_name="final model, stage-wise margins (second look, disclosed)"):
        mlflow.log_params(
            {
                **r31.SETTINGS,
                "calibration": "margin per predicted life stage",
                "early_wear_above": EARLY_WEAR,
                "judges_used": "second look",
            }
        )
        mlflow.log_metrics({f"judges_{k}": v for k, v in overall.items()})
        mlflow.log_artifact(str(OUT_FILE))


if __name__ == "__main__":
    main()
