"""Experiment 24: does using the every-10th-second moments directly beat flight summaries?

Version 7 (all 60 training engines), the same 4 rounds by engine (seed 42); per round the
healthy-engine model learns from the learning engines only. Judges are not used.
Contestants (middle value only):
- flight:  one row per flight (flight table + own baseline + phases), boosting (decision 005)
- moment:  one row per moment (conditions, residuals at that moment, phase, position in the
           flight, plus the engine's history); boosting; a flight's prediction = mean of its moments
- encoder: a small 1-D convolutional network reads each flight's whole sequence of moments, learns
           its own flight summary, joins it with the engine's history, and outputs the RUL
Rule, fixed in advance: a new way is kept if its worn-flight RMSE is at least 3% lower than flight.
"""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from torch import nn

from aerowatch.features.aggregate import summarise_flights
from aerowatch.features.condition_norm import CONDITIONS, SENSORS, HealthyEngineModel
from aerowatch.features.trends import add_trends

MOMENTS_FILE = Path("data/processed/moments.parquet")
SCHEDULE_FILE = Path("data/schedule.csv")
OUT_FILE = Path("docs/data/moment_level.csv")
TRACKING_URI = "http://localhost:5000"
EXPERIMENT = "rul-model"
SEED = 42
N_FOLDS = 4
TRAIN_EVERY = (
    1  # moment-level boosting: use every n-th moment for training (2-3 if memory runs out)
)
END_OF_LIFE = 40
BASELINE_FLIGHTS = 10
CRUISE_SHARE = 0.9
KEYS = ["file", "unit", "cycle"]
BOOST = {"max_leaf_nodes": 31, "min_samples_leaf": 10, "learning_rate": 0.1, "max_iter": 200}
NOT_INPUTS = ["file", "unit", "engine", "health_state", "rul", "rul_label"]
CONTESTANTS = ("flight", "moment", "encoder")
RUL_SCALE = 100.0
BATCH = 32
MAX_EPOCHS = 40
PATIENCE = 6


def rmse(errors) -> float:
    errors = np.asarray(errors)
    return float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")


# ---------- shared feature building (as in decision 005) ----------
def label_phases(residuals: pd.DataFrame) -> np.ndarray:
    """0 = climb, 1 = cruise (within 10% of the flight's highest altitude), 2 = descent."""
    flight = [residuals[k] for k in KEYS]
    peak = residuals.groupby(KEYS)["alt"].transform("max")
    cruise = residuals["alt"] >= CRUISE_SHARE * peak
    cruise_t = residuals["t"].where(cruise)
    first, last = (
        cruise_t.groupby(flight).transform("min"),
        cruise_t.groupby(flight).transform("max"),
    )
    return np.select([cruise, residuals["t"] < first, residuals["t"] > last], [1, 0, 2], default=1)


def phase_means(residuals: pd.DataFrame, phases: np.ndarray) -> pd.DataFrame:
    names = np.array(["climb", "cruise", "descent"])[phases]
    means = residuals.assign(phase=names).groupby([*KEYS, "phase"])[SENSORS].mean().unstack("phase")
    means.columns = [f"{s}_{p}" for s, p in means.columns]
    return means.reset_index()


def add_own_baseline(table: pd.DataFrame) -> pd.DataFrame:
    """Each sensor's flight residual minus the engine's own average over its first 10 flights."""
    table = table.sort_values(KEYS).reset_index(drop=True)
    engine = [table["file"], table["unit"]]
    early = table["cycle"] <= BASELINE_FLIGHTS
    for sensor in SENSORS:
        running = table.groupby(["file", "unit"])[f"{sensor}_mean"].transform(
            lambda v: v.expanding().mean()
        )
        baseline = running.where(early).groupby(engine).ffill()
        table[f"{sensor}_vs_own"] = table[f"{sensor}_mean"] - baseline
    return table


def booster() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="quantile", quantile=0.5, random_state=SEED, **BOOST)


# ---------- way 2: the flight encoder ----------
class FlightEncoder(nn.Module):
    def __init__(self, channels: int, history_size: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, 32, 7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, 7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(64, 64, 7, stride=2, padding=3),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(64 + history_size, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        patterns = self.conv(x)  # (batch, 64, about length / 8)
        keep = mask[:, ::8][:, : patterns.shape[2]].unsqueeze(1)
        summary = (patterns * keep).sum(2) / keep.sum(2).clamp(min=1.0)
        return self.head(torch.cat([summary, history], dim=1)).squeeze(1)


def flight_sequences(rows: pd.DataFrame, channels: list[str]) -> tuple[pd.DataFrame, list]:
    """One array (moments x channels) per flight, in the order of the returned flight keys."""
    rows = rows.sort_values([*KEYS, "t"])
    sizes = rows.groupby(KEYS, sort=True).size()
    arrays = np.split(rows[channels].to_numpy(np.float32), np.cumsum(sizes.to_numpy())[:-1])
    return sizes.reset_index()[KEYS], arrays


def make_batches(indices: np.ndarray, arrays: list, history: np.ndarray, target: np.ndarray):
    """Batches of flights with similar length (little padding), with a mask of real moments."""
    by_length = indices[np.argsort([len(arrays[i]) for i in indices])]
    for chunk in np.array_split(by_length, max(1, int(np.ceil(len(by_length) / BATCH)))):
        longest = max(len(arrays[i]) for i in chunk)
        x = np.zeros((len(chunk), arrays[0].shape[1], longest), dtype=np.float32)
        mask = np.zeros((len(chunk), longest), dtype=np.float32)
        for j, i in enumerate(chunk):
            x[j, :, : len(arrays[i])] = arrays[i].T
            mask[j, : len(arrays[i])] = 1.0
        yield (
            torch.tensor(x),
            torch.tensor(mask),
            torch.tensor(history[chunk]),
            torch.tensor(target[chunk]),
            chunk,
        )


def encoder_predict(rows, flights, learn_engines, history_columns) -> pd.Series:
    """Train the flight encoder on the learning engines; predict every other flight."""
    channels = [*CONDITIONS, *SENSORS, "position"]
    learning_rows = rows[rows["engine"].isin(learn_engines)]
    mean, std = learning_rows[channels].mean(), learning_rows[channels].std().replace(0, 1.0)
    scaled = rows.assign(**{c: (rows[c] - mean[c]) / std[c] for c in channels})
    keys, arrays = flight_sequences(scaled, channels)

    extra = [c for c in history_columns if c not in KEYS]
    table = keys.merge(flights[[*KEYS, "engine", "rul", *extra]], on=KEYS, how="left")
    learning = table["engine"].isin(learn_engines).to_numpy()
    h_mean = table.loc[learning, history_columns].mean()
    h_std = table.loc[learning, history_columns].std().replace(0, 1.0)
    history = ((table[history_columns] - h_mean) / h_std).fillna(0.0).to_numpy(np.float32)
    target = (table["rul"].to_numpy() / RUL_SCALE).astype(np.float32)

    rng = np.random.default_rng(SEED)
    engines = np.array(sorted(learn_engines))
    val_engines = set(rng.choice(engines, size=max(1, int(0.15 * len(engines))), replace=False))
    is_val = table["engine"].isin(val_engines).to_numpy()
    fit_idx = np.where(learning & ~is_val)[0]
    val_idx = np.where(learning & is_val)[0]
    test_idx = np.where(~learning)[0]

    torch.manual_seed(SEED)
    model = FlightEncoder(len(channels), len(history_columns))
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, waited = float("inf"), None, 0
    for _ in range(MAX_EPOCHS):
        model.train()
        batches = list(make_batches(fit_idx, arrays, history, target))
        for k in rng.permutation(len(batches)):
            x, mask, h, y, _ = batches[k]
            optimiser.zero_grad()
            loss = (model(x, mask, h) - y).abs().mean()  # middle value = median = absolute error
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            val_loss = np.mean(
                [
                    (model(x, m, h) - y).abs().mean().item()
                    for x, m, h, y, _ in make_batches(val_idx, arrays, history, target)
                ]
            )
        if val_loss < best:
            best, waited = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)

    predicted = np.zeros(len(table), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for x, mask, h, _, chunk in make_batches(test_idx, arrays, history, target):
            predicted[chunk] = model(x, mask, h).numpy() * RUL_SCALE
    table["encoder"] = predicted
    return table.loc[test_idx, [*KEYS, "encoder"]]


def main() -> None:
    moments = pd.read_parquet(MOMENTS_FILE, filters=[("split", "==", "dev")])
    known = moments.groupby("engine", as_index=False)[["file", "unit", "stage"]].first()
    facts = pd.read_csv(SCHEDULE_FILE).groupby("engine", as_index=False)["failure_type"].first()

    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    parts = []
    for fold, (learn_idx, _) in enumerate(folds.split(known, known["stage"]), start=1):
        learn_engines = set(known.loc[learn_idx, "engine"])
        healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(learn_engines)])
        residuals = healthy.residuals(moments)
        phases = label_phases(residuals)

        # flight level (the current best)
        flights = add_trends(summarise_flights(residuals)).merge(
            phase_means(residuals, phases), on=KEYS
        )
        flights = add_own_baseline(flights).merge(
            known[["file", "unit", "engine"]], on=["file", "unit"]
        )
        flight_features = [c for c in flights.columns if c not in NOT_INPUTS]
        is_learn = flights["engine"].isin(learn_engines)
        flight_model = booster().fit(
            flights.loc[is_learn, flight_features], flights.loc[is_learn, "rul"]
        )
        test_flights = flights[~is_learn].copy()
        test_flights["flight"] = flight_model.predict(test_flights[flight_features])

        # the engine's history, shared by way 1 and way 2
        history = ["flight_class", "flight_seconds"] + [
            c for c in flights.columns if c.endswith(("_avg5", "_slope10", "_vs_own"))
        ]

        # way 1: moment level
        rows = residuals[[*KEYS, "t", *CONDITIONS, *SENSORS]].assign(phase=phases)
        rows = rows.merge(flights[[*KEYS, "engine", "rul", *history]], on=KEYS)
        rows["position"] = rows["t"] / rows["flight_seconds"].clip(lower=1)
        moment_features = [*CONDITIONS, *SENSORS, "phase", "position", "cycle", *history]
        learn_rows = rows[rows["engine"].isin(learn_engines)].iloc[::TRAIN_EVERY]
        moment_model = booster().fit(learn_rows[moment_features], learn_rows["rul"])
        test_rows = rows[~rows["engine"].isin(learn_engines)]
        per_flight = test_rows[KEYS].assign(moment=moment_model.predict(test_rows[moment_features]))
        per_flight = per_flight.groupby(KEYS, as_index=False)["moment"].mean()
        del learn_rows, moment_model

        # way 2: flight encoder
        encoded = encoder_predict(rows, flights, learn_engines, ["cycle", *history])

        parts.append(
            test_flights[[*KEYS, "engine", "health_state", "rul", "flight"]]
            .merge(per_flight, on=KEYS)
            .merge(encoded, on=KEYS)
        )
        print(f"round {fold} done")

    results = pd.concat(parts, ignore_index=True).merge(facts, on="engine")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.round(3).to_csv(OUT_FILE, index=False)

    worn = results["health_state"] == 0
    end = results["rul"] <= END_OF_LIFE
    summary = pd.DataFrame(
        {
            name: {
                "rmse_all": rmse(results[name] - results["rul"]),
                "rmse_worn": rmse((results[name] - results["rul"])[worn]),
                "rmse_end": rmse((results[name] - results["rul"])[end]),
            }
            for name in CONTESTANTS
        }
    ).T
    by_kind = (
        results[worn]
        .groupby("failure_type")
        .apply(lambda g: pd.Series({name: rmse(g[name] - g["rul"]) for name in CONTESTANTS}))
    )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="flight vs moment level vs flight encoder (v7)"):
        mlflow.log_params(
            {
                **BOOST,
                "version": 7,
                "train_every": TRAIN_EVERY,
                "encoder": "3 conv layers + history, 1 seed",
                "judges_used": False,
            }
        )
        for name, row in summary.iterrows():
            mlflow.log_metrics({f"{name}_{k}": v for k, v in row.items()})
        mlflow.log_artifact(str(OUT_FILE))

    print("\nv7, 4 rounds (in flights, against the real RUL):")
    print(summary.round(2))
    print("\nworn flights, by kind of wear:")
    print(by_kind.round(2).sort_values("flight", ascending=False))
    for name in ("moment", "encoder"):
        gain = 1 - summary.loc[name, "rmse_worn"] / summary.loc["flight", "rmse_worn"]
        print(
            f"{name}: worn-flight error {gain:.1%} lower than flight level -> "
            f"{'kept' if gain >= 0.03 else 'not kept'}"
        )


if __name__ == "__main__":
    main()
