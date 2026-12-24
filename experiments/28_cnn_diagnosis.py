"""Experiment 28: why did the dilated CNN fail on new engines? Diagnosis variants, judged honestly.

Version 7, the same 4 rounds by engine as before (seed 42). Development rounds 1-2: their test
engines (30 engines) judge the variants. Rounds 3-4 stay untouched for the final confirmation.
Per round: healthy-engine model and scaling from the learning engines; early stopping on 20% of the
learning engines; judges not used.
Variants (each 3 networks averaged):
  A frozen CNN (experiment 26)
  B + own baseline on the input (residual minus the engine's own first-10-flights average, past only)
  C + age and history into the final layer (flight number, class, length, trends, own baseline)
  D + weight averaging (exponential moving average of the weights)
Gradient boosting (decision 005) is scored on the same test engines.
"""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from aerowatch.features.aggregate import summarise_flights
from aerowatch.features.condition_norm import CONDITIONS, SENSORS, HealthyEngineModel
from aerowatch.features.trends import add_trends

MOMENTS_FILE = Path("data/processed/moments.parquet")
SCHEDULE_FILE = Path("data/schedule.csv")
OUT_FILE = Path("docs/data/cnn_diagnosis.csv")
TRACKING_URI = "http://localhost:5000"
EXPERIMENT = "rul-winner-cnn"
SEED = 42
N_FOLDS = 4
DEV_ROUNDS = (1, 2)
VAL_SHARE = 0.2
BATCH = 32
SAMPLES_PER_EPOCH = 2000
MAX_EPOCHS = 60
PATIENCE = 10
RUL_SCALE = 100.0
END_OF_LIFE = 40
QUANTILES = (0.1, 0.5, 0.9)
BASELINE_FLIGHTS = 10
CRUISE_SHARE = 0.9
KEYS = ["file", "unit", "cycle"]
CHANNELS = [*CONDITIONS, *SENSORS, "new_flight"]
BOOST = {"max_leaf_nodes": 31, "min_samples_leaf": 10, "learning_rate": 0.1, "max_iter": 200}
NOT_INPUTS = ["file", "unit", "engine", "health_state", "rul", "rul_label"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIG = {
    "window": 4096,
    "downsample": 4,
    "levels": 9,
    "width": 64,
    "dropout": 0.3,
    "learning_rate": 3e-4,
    "weight_decay": 1e-3,
    "seeds": 3,
    "ema_decay": 0.999,
    "own_input": False,
    "history": False,
    "ema": False,
}
VARIANTS = {
    "A frozen CNN": {},
    "B + own baseline on input": {"own_input": True},
    "C + age and history": {"own_input": True, "history": True},
    "D + weight averaging": {"own_input": True, "history": True, "ema": True},
}


def rmse(errors) -> float:
    errors = np.asarray(errors, dtype=float)
    return float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")


# ---------- flight table (decision 005): used by boosting and for the CNN's history ----------
def flight_table(residuals: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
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
    return table.merge(known[["file", "unit", "engine"]], on=["file", "unit"])


# ---------- one round: data prepared once, reused by every variant ----------
def prepare_round(moments: pd.DataFrame, known: pd.DataFrame, fold: int) -> dict:
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    learn_idx, test_idx = list(folds.split(known, known["stage"]))[fold - 1]
    learn = known.loc[learn_idx, "engine"].to_numpy()
    test = known.loc[test_idx, "engine"].to_numpy()
    rng = np.random.default_rng(SEED + fold)
    val = rng.choice(learn, size=int(VAL_SHARE * len(learn)), replace=False)
    train = np.array([e for e in learn if e not in set(val)])

    healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(set(learn))])
    residuals = healthy.residuals(moments)
    table = flight_table(residuals, known)

    # own baseline per flight (past only) = flight mean - flight vs_own, for every sensor
    baseline = table[["engine", "cycle"]].copy()
    for s in SENSORS:
        baseline[s] = table[f"{s}_mean"] - table[f"{s}_vs_own"]
    own = residuals[["engine", "cycle"]].merge(baseline, on=["engine", "cycle"], how="left")
    residuals_own = residuals.copy()
    residuals_own[SENSORS] = residuals[SENSORS].to_numpy() - own[SENSORS].to_numpy()

    history_columns = ["cycle", "flight_class", "flight_seconds"] + [
        c for c in table.columns if c.endswith(("_avg5", "_slope10", "_vs_own"))
    ]
    learn_flights = table[table["engine"].isin(set(learn))]
    h_mean = learn_flights[history_columns].mean()
    h_std = learn_flights[history_columns].std().replace(0, 1.0)

    def scaled(frame: pd.DataFrame) -> tuple:
        rows = frame[frame["engine"].isin(set(learn))]
        return rows[CHANNELS].mean(), rows[CHANNELS].std().replace(0, 1.0)

    mean_raw, std_raw = scaled(residuals)
    mean_own, std_own = scaled(residuals_own)
    order = ["engine", "cycle", "t"]
    raw = residuals.sort_values(order)
    own_sorted = residuals_own.loc[raw.index]
    x_raw = ((raw[CHANNELS] - mean_raw) / std_raw).to_numpy(np.float16)
    x_own = ((own_sorted[CHANNELS] - mean_own) / std_own).to_numpy(np.float16)
    history = ((table[history_columns] - h_mean) / h_std).fillna(0.0)

    series, start = {}, 0
    tables = dict(tuple(table.groupby("engine", sort=False)))
    for engine, block in raw.groupby("engine", sort=False):
        flights = block.groupby("cycle", sort=True)
        size = len(block)
        engine_flights = tables[engine].sort_values("cycle")
        series[engine] = {
            "x": x_raw[start : start + size],
            "x_own": x_own[start : start + size],
            "ends": np.cumsum(flights.size().to_numpy()),
            "cycle": flights.size().index.to_numpy(),
            "rul": flights["rul"].first().to_numpy(np.float32),
            "worn": (flights["health_state"].first() == 0).to_numpy(),
            "history": history.loc[engine_flights.index].to_numpy(np.float32),
        }
        start += size
    return {
        "fold": fold,
        "series": series,
        "table": table,
        "train": train,
        "val": val,
        "learn": learn,
        "test": test,
        "history_size": len(history_columns),
    }


def worn_flights(series: dict, engines) -> list:
    return [(e, i) for e in engines for i in np.where(series[e]["worn"])[0]]


def make_batch(series: dict, picks: list, config: dict) -> tuple:
    window, key = config["window"], ("x_own" if config["own_input"] else "x")
    x = np.zeros((len(picks), len(CHANNELS), window), dtype=np.float32)
    mask = np.zeros((len(picks), window), dtype=np.float32)
    y = np.zeros(len(picks), dtype=np.float32)
    h = np.stack([series[e]["history"][i] for e, i in picks])
    for row, (engine, flight) in enumerate(picks):
        end = series[engine]["ends"][flight]
        segment = series[engine][key][max(0, end - window) : end]
        x[row, :, window - len(segment) :] = segment.T
        mask[row, window - len(segment) :] = 1.0
        y[row] = series[engine]["rul"][flight] / RUL_SCALE
    return tuple(torch.tensor(a, device=DEVICE) for a in (x, mask, h, y))


# ---------- the network ----------
class Block(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(8, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.drop(torch.relu(self.norm(self.conv(h))))


class DilatedCNN(nn.Module):
    def __init__(self, config: dict, history_size: int) -> None:
        super().__init__()
        self.downsample, width = config["downsample"], config["width"]
        self.use_history = config["history"]
        self.down = nn.Conv1d(len(CHANNELS), width, self.downsample, stride=self.downsample)
        self.blocks = nn.Sequential(
            *[Block(width, 2**i, config["dropout"]) for i in range(config["levels"])]
        )
        extra = history_size if self.use_history else 0
        self.head = nn.Sequential(
            nn.Linear(width + extra, 64), nn.ReLU(), nn.Linear(64, len(QUANTILES))
        )

    def forward(self, x, mask, history):
        h = self.blocks(self.down(x))
        keep = mask[:, :: self.downsample][:, : h.shape[2]].unsqueeze(1)
        summary = (h * keep).sum(2) / keep.sum(2).clamp(min=1.0)
        if self.use_history:
            summary = torch.cat([summary, history], dim=1)
        return self.head(summary)


def pinball(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    losses = []
    for i, q in enumerate(QUANTILES):
        error = target - prediction[:, i]
        losses.append(torch.maximum(q * error, (q - 1) * error).mean())
    return sum(losses)


def predict(model, series: dict, picks: list, config: dict) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        for start in range(0, len(picks), BATCH):
            x, mask, h, _ = make_batch(series, picks[start : start + BATCH], config)
            outputs.append(model(x, mask, h).float().cpu().numpy())
    return np.concatenate(outputs) * RUL_SCALE


def train_network(prepared: dict, config: dict, seed: int, report=None):
    """Train one network; early stopping on the validation engines; returns the best model."""
    series = prepared["series"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = DilatedCNN(config, prepared["history_size"]).to(DEVICE)
    scorer = model
    if config["ema"]:
        scorer = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(config["ema_decay"]))
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    pool = worn_flights(series, prepared["train"])
    val_picks = worn_flights(series, prepared["val"])
    val_real = np.array([series[e]["rul"][i] for e, i in val_picks])
    best, best_state, waited = float("inf"), None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for _ in range(SAMPLES_PER_EPOCH // BATCH):
            picks = [pool[k] for k in rng.integers(0, len(pool), BATCH)]
            x, mask, h, y = make_batch(series, picks, config)
            optimiser.zero_grad()
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                prediction = model(x, mask, h)
            loss = pinball(prediction.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            if config["ema"]:
                scorer.update_parameters(model)
        values = np.sort(predict(scorer, series, val_picks, config), axis=1)
        val_rmse = rmse(values[:, 1] - val_real)
        if report is not None:
            report(epoch, val_rmse)
        if val_rmse < best:
            best, waited = val_rmse, 0
            best_state = {k: v.detach().clone() for k, v in scorer.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    scorer.load_state_dict(best_state)
    return scorer, best


def run_config(prepared: dict, config: dict, report=None) -> dict:
    """Average config['seeds'] networks; predictions for the round's test and training flights."""
    series = prepared["series"]
    test_picks = worn_flights(series, prepared["test"])
    train_picks = worn_flights(series, prepared["train"])
    train_picks = [
        train_picks[k]
        for k in np.random.default_rng(0).choice(
            len(train_picks), size=min(600, len(train_picks)), replace=False
        )
    ]
    test_out, train_out, val_scores = [], [], []
    for seed in range(config["seeds"]):
        model, val_best = train_network(prepared, config, seed, report)
        test_out.append(predict(model, series, test_picks, config))
        train_out.append(predict(model, series, train_picks, config))
        val_scores.append(val_best)
        del model
        torch.cuda.empty_cache()
    test_values = np.sort(np.mean(test_out, axis=0), axis=1)
    train_values = np.sort(np.mean(train_out, axis=0), axis=1)
    frame = pd.DataFrame(
        {
            "engine": [e for e, _ in test_picks],
            "cycle": [series[e]["cycle"][i] for e, i in test_picks],
            "rul": [series[e]["rul"][i] for e, i in test_picks],
            "low": test_values[:, 0],
            "cnn": test_values[:, 1],
            "high": test_values[:, 2],
        }
    )
    train_real = np.array([series[e]["rul"][i] for e, i in train_picks])
    return {
        "frame": frame,
        "train_rmse": rmse(train_values[:, 1] - train_real),
        "val_rmse": float(np.mean(val_scores)),
    }


def boosting_predictions(prepared: dict) -> pd.DataFrame:
    table = prepared["table"]
    features = [c for c in table.columns if c not in NOT_INPUTS]
    learn = table[table["engine"].isin(set(prepared["learn"]))]
    test = table[table["engine"].isin(set(prepared["test"])) & (table["health_state"] == 0)]
    model = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, random_state=SEED, **BOOST)
    model.fit(learn[features], learn["rul"])
    return test[["engine", "cycle"]].assign(boosting=model.predict(test[features]))


def load_data() -> tuple:
    moments = pd.read_parquet(MOMENTS_FILE, filters=[("split", "==", "dev")])
    moments["new_flight"] = (moments["t"] == 0).astype(np.float32)
    known = moments.groupby("engine", as_index=False)[["file", "unit", "stage"]].first()
    kinds = pd.read_csv(SCHEDULE_FILE).groupby("engine")["failure_type"].first()
    return moments, known, kinds


def main() -> None:
    print(f"device: {DEVICE}")
    moments, known, kinds = load_data()
    rounds = []
    for fold in DEV_ROUNDS:
        rounds.append(prepare_round(moments, known, fold))
        print(f"development round {fold} prepared")
    boosted = pd.concat([boosting_predictions(p) for p in rounds], ignore_index=True)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    rows, frames = [], []
    for name, changes in VARIANTS.items():
        config = {**CONFIG, **changes}
        print(f"\n=== {name} ===")
        results = [run_config(p, config) for p in rounds]
        frame = pd.concat([r["frame"] for r in results], ignore_index=True)
        frame = frame.merge(boosted, on=["engine", "cycle"])
        frame["variant"] = name
        frames.append(frame)
        end = frame["rul"] <= END_OF_LIFE
        row = {
            "variant": name,
            "rmse_worn": rmse(frame["cnn"] - frame["rul"]),
            "rmse_end": rmse((frame["cnn"] - frame["rul"])[end]),
            "boosting_rmse_worn": rmse(frame["boosting"] - frame["rul"]),
            "train_rmse": float(np.mean([r["train_rmse"] for r in results])),
            "val_rmse": float(np.mean([r["val_rmse"] for r in results])),
            "raw_coverage": float(
                ((frame["rul"] >= frame["low"]) & (frame["rul"] <= frame["high"])).mean()
            ),
        }
        rows.append(row)
        with mlflow.start_run(run_name=f"diagnosis: {name}"):
            mlflow.log_params({**config, "judged_on": "development rounds 1-2, test engines"})
            mlflow.log_metrics({k: v for k, v in row.items() if k != "variant"})
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})

    summary = pd.DataFrame(rows).set_index("variant")
    everything = pd.concat(frames, ignore_index=True)
    everything["kind"] = everything["engine"].map(kinds)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    everything.round(3).to_csv(OUT_FILE, index=False)

    print("\ndevelopment rounds 1-2, 30 test engines, worn flights (in flights):")
    print(summary.round(2))
    by_kind = (
        everything.groupby(["kind", "variant"])
        .apply(lambda g: rmse(g["cnn"] - g["rul"]))
        .unstack("variant")
    )
    by_kind["boosting"] = (
        everything[everything["variant"] == next(iter(VARIANTS))]
        .groupby("kind")
        .apply(lambda g: rmse(g["boosting"] - g["rul"]))
    )
    print("\nby kind of wear:")
    print(by_kind.round(2))


if __name__ == "__main__":
    main()
