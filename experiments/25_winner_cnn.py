"""Experiment 25: a faithful version of the PHM 2021 winner's approach, built, debugged and tuned.

Input: each engine's residual moments (every 10th second, healthy-engine model of the learning
engines) joined across its flights in order; one example = the last `window` moments ending at the
end of a flight, target = RUL after that flight. Trained on worn flights (as the winner sampled
with the health label). Model: dilated 1-D CNN, average over time, low/middle/high (pinball loss).

Modes:
  debug   - train and test on the same 3 engines: a working network must nearly memorise them
  develop - version 7, round 1: 80% of the learning engines learn, 20% are validation; one network
  tune    - the same split; several configurations, each 3 networks (seeds) averaged
Boosting is trained and scored on the same split. Test engines and judges are not touched.
"""

import sys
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
TRACKING_URI = "http://localhost:5000"
EXPERIMENT = "rul-winner-cnn"
SEED = 42
N_FOLDS = 4
VAL_SHARE = 0.2
BATCH = 32
SAMPLES_PER_EPOCH = 2000
MAX_EPOCHS = 60
PATIENCE = 10
RUL_SCALE = 100.0
QUANTILES = (0.1, 0.5, 0.9)
CHANNELS = [*CONDITIONS, *SENSORS, "new_flight"]
BASELINE_FLIGHTS = 10
CRUISE_SHARE = 0.9
KEYS = ["file", "unit", "cycle"]
BOOST = {"max_leaf_nodes": 31, "min_samples_leaf": 10, "learning_rate": 0.1, "max_iter": 200}
NOT_INPUTS = ["file", "unit", "engine", "health_state", "rul", "rul_label"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE_CONFIG = {
    "window": 8192,
    "downsample": 4,
    "levels": 10,
    "width": 64,
    "dropout": 0.1,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "seeds": 1,
}
TUNE_CONFIGS = {
    "a short + slower, light regularisation": {
        "seeds": 3,
        "learning_rate": 3e-4,
        "window": 4096,
        "levels": 9,
    },
    "b even shorter window": {
        "seeds": 3,
        "learning_rate": 3e-4,
        "dropout": 0.3,
        "weight_decay": 1e-3,
        "window": 2048,
        "levels": 8,
    },
    "c config 5 with 5 networks": {
        "seeds": 5,
        "learning_rate": 3e-4,
        "dropout": 0.3,
        "weight_decay": 1e-3,
        "window": 4096,
        "levels": 9,
    },
    "d config 5, wider": {
        "seeds": 3,
        "learning_rate": 3e-4,
        "dropout": 0.3,
        "weight_decay": 1e-3,
        "window": 4096,
        "levels": 9,
        "width": 96,
    },
}


def rmse(errors) -> float:
    errors = np.asarray(errors, dtype=float)
    return float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")


# ---------- the engine series and windows ----------
def engine_series(residuals: pd.DataFrame, mean: pd.Series, std: pd.Series) -> dict:
    """Per engine: scaled channels for all its moments in order, and per flight: the index where
    the flight ends, its RUL and whether it is worn."""
    residuals = residuals.sort_values(["engine", "cycle", "t"])
    scaled = (residuals[CHANNELS] - mean) / std
    series = {}
    for engine, block in residuals.groupby("engine", sort=False):
        flights = block.groupby("cycle", sort=True)
        series[engine] = {
            "x": scaled.loc[block.index].to_numpy(np.float16),
            "ends": np.cumsum(flights.size().to_numpy()),
            "rul": flights["rul"].first().to_numpy(np.float32),
            "worn": (flights["health_state"].first() == 0).to_numpy(),
        }
    return series


def make_batch(series: dict, picks: list, window: int) -> tuple:
    """picks = [(engine, flight index)]; windows padded at the front, mask 1 = real moment."""
    x = np.zeros((len(picks), len(CHANNELS), window), dtype=np.float32)
    mask = np.zeros((len(picks), window), dtype=np.float32)
    y = np.zeros(len(picks), dtype=np.float32)
    for row, (engine, flight) in enumerate(picks):
        end = series[engine]["ends"][flight]
        segment = series[engine]["x"][max(0, end - window) : end]
        x[row, :, window - len(segment) :] = segment.T
        mask[row, window - len(segment) :] = 1.0
        y[row] = series[engine]["rul"][flight] / RUL_SCALE
    return (
        torch.tensor(x, device=DEVICE),
        torch.tensor(mask, device=DEVICE),
        torch.tensor(y, device=DEVICE),
    )


def worn_flights(series: dict, engines) -> list:
    return [(e, i) for e in engines for i in np.where(series[e]["worn"])[0]]


# ---------- the dilated CNN ----------
class Block(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(8, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.drop(torch.relu(self.norm(self.conv(h))))


class DilatedCNN(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.downsample = config["downsample"]
        width = config["width"]
        self.down = nn.Conv1d(len(CHANNELS), width, self.downsample, stride=self.downsample)
        self.blocks = nn.Sequential(
            *[Block(width, 2**i, config["dropout"]) for i in range(config["levels"])]
        )
        self.head = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, len(QUANTILES)))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.down(x))
        keep = mask[:, :: self.downsample][:, : h.shape[2]].unsqueeze(1)
        return self.head((h * keep).sum(2) / keep.sum(2).clamp(min=1.0))


def pinball(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    losses = []
    for i, q in enumerate(QUANTILES):
        error = target - prediction[:, i]
        losses.append(torch.maximum(q * error, (q - 1) * error).mean())
    return sum(losses)


def predict(model: DilatedCNN, series: dict, picks: list, window: int) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        for start in range(0, len(picks), BATCH):
            x, mask, _ = make_batch(series, picks[start : start + BATCH], window)
            outputs.append(model(x, mask).float().cpu().numpy())
    return np.concatenate(outputs) * RUL_SCALE


def train(
    series: dict,
    train_engines,
    val_engines,
    config: dict,
    seed: int,
    epochs: int,
    patience: int | None,
    log_prefix: str | None,
) -> DilatedCNN:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    window = config["window"]
    model = DilatedCNN(config).to(DEVICE)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    pool, val_picks = worn_flights(series, train_engines), worn_flights(series, val_engines)
    val_real = np.array([series[e]["rul"][i] for e, i in val_picks])
    best, best_state, waited = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for _ in range(SAMPLES_PER_EPOCH // BATCH):
            picks = [pool[k] for k in rng.integers(0, len(pool), BATCH)]
            x, mask, y = make_batch(series, picks, window)
            optimiser.zero_grad()
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                prediction = model(x, mask)
            loss = pinball(prediction.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            losses.append(loss.item())
        val_rmse = rmse(np.sort(predict(model, series, val_picks, window), axis=1)[:, 1] - val_real)
        print(
            f"  seed {seed} epoch {epoch:3d}  train loss {np.mean(losses):.4f}  "
            f"validation RMSE {val_rmse:.2f}"
        )
        if log_prefix is not None:
            mlflow.log_metrics(
                {
                    f"{log_prefix}train_loss": float(np.mean(losses)),
                    f"{log_prefix}val_rmse_worn": val_rmse,
                },
                step=epoch,
            )
        if val_rmse < best:
            best, waited = val_rmse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif patience is not None:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model


def averaged_prediction(series, train_engines, val_engines, config, log: bool) -> np.ndarray:
    """Train config["seeds"] networks and average their low/middle/high on the validation flights."""
    picks = worn_flights(series, val_engines)
    outputs = []
    for seed in range(config["seeds"]):
        model = train(
            series,
            train_engines,
            val_engines,
            config,
            seed,
            MAX_EPOCHS,
            PATIENCE,
            log_prefix=f"seed{seed}_" if log else None,
        )
        outputs.append(predict(model, series, picks, config["window"]))
        del model
        torch.cuda.empty_cache()
    return np.sort(np.mean(outputs, axis=0), axis=1)


# ---------- boosting on the same split (the reference) ----------
def boosting_reference(residuals, known, train_engines, val_engines) -> tuple:
    flight = [residuals[k] for k in KEYS]
    peak = residuals.groupby(KEYS)["alt"].transform("max")
    cruise = residuals["alt"] >= CRUISE_SHARE * peak
    cruise_t = residuals["t"].where(cruise)
    first, last = (
        cruise_t.groupby(flight).transform("min"),
        cruise_t.groupby(flight).transform("max"),
    )
    phase = np.select(
        [cruise, residuals["t"] < first, residuals["t"] > last],
        ["cruise", "climb", "descent"],
        default="cruise",
    )
    means = residuals.assign(phase=phase).groupby([*KEYS, "phase"])[SENSORS].mean().unstack("phase")
    means.columns = [f"{s}_{p}" for s, p in means.columns]
    table = add_trends(summarise_flights(residuals)).merge(means.reset_index(), on=KEYS)
    table = table.sort_values(KEYS).reset_index(drop=True)
    early = table["cycle"] <= BASELINE_FLIGHTS
    for sensor in SENSORS:
        running = table.groupby(["file", "unit"])[f"{sensor}_mean"].transform(
            lambda v: v.expanding().mean()
        )
        baseline = running.where(early).groupby([table["file"], table["unit"]]).ffill()
        table[f"{sensor}_vs_own"] = table[f"{sensor}_mean"] - baseline
    table = table.merge(known[["file", "unit", "engine"]], on=["file", "unit"])
    features = [c for c in table.columns if c not in NOT_INPUTS]
    learn = table[table["engine"].isin(train_engines)]
    val = table[table["engine"].isin(val_engines) & (table["health_state"] == 0)]
    model = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, random_state=SEED, **BOOST)
    predicted = model.fit(learn[features], learn["rul"]).predict(val[features])
    return rmse(predicted - val["rul"].to_numpy()), val.assign(boosting=predicted)


def by_kind(series, picks, middle, kinds) -> pd.Series:
    frame = pd.DataFrame(
        {
            "engine": [e for e, _ in picks],
            "real": [series[e]["rul"][i] for e, i in picks],
            "cnn": middle,
        }
    )
    frame["kind"] = frame["engine"].map(kinds)
    return frame.groupby("kind").apply(lambda g: rmse(g["cnn"] - g["real"]))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "debug"
    print(f"mode: {mode}, device: {DEVICE}")
    moments = pd.read_parquet(MOMENTS_FILE, filters=[("split", "==", "dev")])
    moments["new_flight"] = (moments["t"] == 0).astype(np.float32)
    known = moments.groupby("engine", as_index=False)[["file", "unit", "stage"]].first()
    kinds = pd.read_csv(SCHEDULE_FILE).groupby("engine")["failure_type"].first()

    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    learn_idx, _ = next(folds.split(known, known["stage"]))
    learn_engines = known.loc[learn_idx, "engine"].to_numpy()
    rng = np.random.default_rng(SEED)
    if mode == "debug":
        train_engines = val_engines = rng.choice(learn_engines, size=3, replace=False)
    else:
        val_engines = rng.choice(
            learn_engines, size=int(VAL_SHARE * len(learn_engines)), replace=False
        )
        train_engines = np.array([e for e in learn_engines if e not in set(val_engines)])
    used = set(train_engines) | set(val_engines)
    data = moments[moments["engine"].isin(used)]

    healthy = HealthyEngineModel().fit(data[data["engine"].isin(set(train_engines))])
    residuals = healthy.residuals(data)
    train_rows = residuals[residuals["engine"].isin(set(train_engines))]
    mean, std = train_rows[CHANNELS].mean(), train_rows[CHANNELS].std().replace(0, 1.0)
    series = engine_series(residuals, mean, std)
    print(f"{len(train_engines)} learning engines, {len(val_engines)} validation engines")

    if mode == "debug":
        model = train(series, train_engines, val_engines, BASE_CONFIG, 0, 40, None, None)
        picks = worn_flights(series, train_engines)
        real = np.array([series[e]["rul"][i] for e, i in picks])
        middle = np.sort(predict(model, series, picks, BASE_CONFIG["window"]), axis=1)[:, 1]
        print(
            f"\nerror on the 3 engines it learned (should be small, about 1-3): "
            f"{rmse(middle - real):.2f}"
        )
        return

    boosting_rmse, boosted = boosting_reference(residuals, known, train_engines, val_engines)
    boosted["kind"] = boosted["engine"].map(kinds)
    table = {"boosting": boosted.groupby("kind").apply(lambda g: rmse(g["boosting"] - g["rul"]))}
    summary = {"boosting": boosting_rmse}
    configs = {"develop": {}} if mode == "develop" else TUNE_CONFIGS
    picks = worn_flights(series, val_engines)
    real = np.array([series[e]["rul"][i] for e, i in picks])

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    for name, changes in configs.items():
        config = {**BASE_CONFIG, **changes}
        print(f"\n=== {name}: {changes or 'base settings'} ===")
        with mlflow.start_run(run_name=f"{mode}: {name}"):
            mlflow.log_params(
                {**config, "train_on": "worn flights", "split": "v7 round 1, 80/20 validation"}
            )
            values = averaged_prediction(series, train_engines, val_engines, config, log=True)
            cnn_rmse = rmse(values[:, 1] - real)
            coverage = float(((real >= values[:, 0]) & (real <= values[:, 2])).mean())
            mlflow.log_metrics(
                {
                    "cnn_val_rmse_worn": cnn_rmse,
                    "cnn_val_coverage_raw": coverage,
                    "boosting_val_rmse_worn": boosting_rmse,
                }
            )
        summary[name] = cnn_rmse
        table[name] = by_kind(series, picks, values[:, 1], kinds)
        print(
            f"{name}: CNN {cnn_rmse:.2f} (raw coverage {coverage:.2f})  vs  "
            f"boosting {boosting_rmse:.2f}"
        )

    print("\nvalidation, worn flights (lower is better):")
    print(pd.Series(summary).round(2).to_string())
    print("\nby kind of wear (validation engines):")
    print(pd.DataFrame(table).round(2))


if __name__ == "__main__":
    main()
