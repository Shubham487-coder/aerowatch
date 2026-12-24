"""Experiment 22: BiLSTM screening against gradient boosting, at version 7 (all 60 engines).

Neural networks need the most data, so if the BiLSTM is not clearly better with all 60 training
engines, it will not be better with fewer. Same 4 rounds by engine as experiments 19-21 (seed 42);
per round the healthy-engine model learns from the learning engines only. Judges are not used.
Both models use the same flight table (own baseline + phases) and output low/middle/high.
BiLSTM: the engine's last 20 flights (padded + mask), features scaled on the learning engines,
quantile loss, early stopping on 15% of the learning engines, 3 seeds averaged.
Rule, fixed in advance: the BiLSTM goes forward only if its worn-flight error (middle value)
is at least 10% lower than boosting's.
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
from aerowatch.features.condition_norm import SENSORS, HealthyEngineModel
from aerowatch.features.trends import add_trends

MOMENTS_FILE = Path("data/processed/moments.parquet")
OUT_FILE = Path("docs/data/bilstm_screening.csv")
TRACKING_URI = "http://localhost:5000"
EXPERIMENT = "rul-model"
SEED = 42
N_FOLDS = 4
END_OF_LIFE = 40
BASELINE_FLIGHTS = 10
CRUISE_SHARE = 0.9
WINDOW = 20  # flights per sequence
SEEDS = (0, 1, 2)
MAX_EPOCHS = 80
PATIENCE = 10
KEYS = ["file", "unit", "cycle"]
QUANTILES = (0.1, 0.5, 0.9)
BOOST = {"max_leaf_nodes": 31, "min_samples_leaf": 10, "learning_rate": 0.1, "max_iter": 200}
NOT_INPUTS = ["file", "unit", "engine", "health_state", "rul", "rul_label"]
RUL_SCALE = 100.0  # the network learns RUL / 100


def rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")


def phase_means(residuals: pd.DataFrame) -> pd.DataFrame:
    """Per flight: mean of each sensor residual in climb, cruise and descent."""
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


def build_table(
    data: pd.DataFrame, healthy: HealthyEngineModel, known: pd.DataFrame
) -> pd.DataFrame:
    residuals = healthy.residuals(data)
    table = add_trends(summarise_flights(residuals)).merge(phase_means(residuals), on=KEYS)
    table = add_own_baseline(table)
    return table.merge(known[["file", "unit", "engine"]], on=["file", "unit"])


# ---------- boosting (the reference) ----------
def boosting_predict(learn, test, features) -> np.ndarray:
    columns = [
        HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=SEED, **BOOST)
        .fit(learn[features], learn["rul"])
        .predict(test[features])
        for q in QUANTILES
    ]
    return np.sort(np.column_stack(columns), axis=1)


# ---------- BiLSTM ----------
def sequences(table: pd.DataFrame, features: list[str], mean, std) -> tuple:
    """For every flight: the engine's last WINDOW flights (scaled), padded at the front,
    with a mask (1 = real flight). Rows keep the table's order."""
    table = table.sort_values(["engine", "cycle"])
    x = ((table[features] - mean) / std).fillna(0.0).to_numpy(dtype=np.float32)
    windows = np.zeros((len(table), WINDOW, len(features)), dtype=np.float32)
    masks = np.zeros((len(table), WINDOW), dtype=np.float32)
    start = 0
    for size in table.groupby("engine", sort=False).size():
        for i in range(size):
            first = max(0, i - WINDOW + 1)
            length = i - first + 1
            windows[start + i, WINDOW - length :] = x[start + first : start + i + 1]
            masks[start + i, WINDOW - length :] = 1.0
        start += size
    return windows, masks, table


class QuantileBiLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        weights = mask.unsqueeze(-1)
        pooled = (out * weights).sum(1) / weights.sum(1).clamp(min=1.0)
        return self.head(pooled)


def pinball(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    losses = []
    for i, q in enumerate(QUANTILES):
        error = target - prediction[:, i]
        losses.append(torch.maximum(q * error, (q - 1) * error).mean())
    return sum(losses)


def train_network(x, m, y, x_val, m_val, y_val, seed: int) -> QuantileBiLSTM:
    torch.manual_seed(seed)
    model = QuantileBiLSTM(x.shape[2])
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    data = [torch.tensor(a) for a in (x, m, y)]
    val = [torch.tensor(a) for a in (x_val, m_val, y_val)]
    best, best_state, waited = float("inf"), None, 0
    generator = torch.Generator().manual_seed(seed)
    for _ in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        for batch in order.split(128):
            optimiser.zero_grad()
            loss = pinball(model(data[0][batch], data[1][batch]), data[2][batch])
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            val_loss = pinball(model(val[0], val[1]), val[2]).item()
        if val_loss < best:
            best, waited = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


def bilstm_predict(learn, test, features) -> tuple[np.ndarray, pd.DataFrame]:
    """Returns predictions (low/middle/high) and the test table in the matching row order."""
    rng = np.random.default_rng(SEED)
    engines = learn["engine"].unique()
    val_engines = set(rng.choice(engines, size=max(1, int(0.15 * len(engines))), replace=False))
    fit, val = learn[~learn["engine"].isin(val_engines)], learn[learn["engine"].isin(val_engines)]
    mean, std = fit[features].mean(), fit[features].std().replace(0, 1.0)

    x, m, fit_sorted = sequences(fit, features, mean, std)
    x_val, m_val, val_sorted = sequences(val, features, mean, std)
    x_test, m_test, test_sorted = sequences(test, features, mean, std)
    y = (fit_sorted["rul"].to_numpy() / RUL_SCALE).astype(np.float32)
    y_val = (val_sorted["rul"].to_numpy() / RUL_SCALE).astype(np.float32)

    outputs = []
    for seed in SEEDS:
        model = train_network(x, m, y, x_val, m_val, y_val, seed)
        with torch.no_grad():
            outputs.append(model(torch.tensor(x_test), torch.tensor(m_test)).numpy())
    return np.sort(np.mean(outputs, axis=0), axis=1) * RUL_SCALE, test_sorted


def scores(values: np.ndarray, test: pd.DataFrame) -> dict:
    low, middle, high = values.T
    real = test["rul"].to_numpy()
    worn = (test["health_state"] == 0).to_numpy()
    end = real <= END_OF_LIFE
    return {
        "rmse_all": rmse(middle - real),
        "rmse_worn": rmse((middle - real)[worn]),
        "rmse_end": rmse((middle - real)[end]),
        "coverage_before_calibration": float(((real >= low) & (real <= high)).mean()),
    }


def main() -> None:
    moments = pd.read_parquet(MOMENTS_FILE, filters=[("split", "==", "dev")])
    known = moments.groupby("engine", as_index=False)[["file", "unit", "stage"]].first()
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for fold, (learn_idx, _) in enumerate(folds.split(known, known["stage"]), start=1):
        learn_engines = set(known.loc[learn_idx, "engine"])
        healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(learn_engines)])
        table = build_table(moments, healthy, known)
        learn = table[table["engine"].isin(learn_engines)]
        test = table[~table["engine"].isin(learn_engines)]
        features = [c for c in table.columns if c not in NOT_INPUTS]

        rows.append(
            {
                "fold": fold,
                "model": "boosting",
                **scores(boosting_predict(learn, test, features), test),
            }
        )
        values, test_sorted = bilstm_predict(learn, test, features)
        rows.append({"fold": fold, "model": "bilstm", **scores(values, test_sorted)})
        print(f"round {fold} done")

    results = pd.DataFrame(rows)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.round(3).to_csv(OUT_FILE, index=False)
    summary = results.groupby("model").mean(numeric_only=True).drop(columns="fold")
    gain = 1 - summary.loc["bilstm", "rmse_worn"] / summary.loc["boosting", "rmse_worn"]

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="screening: bilstm vs boosting (v7)"):
        mlflow.log_params(
            {
                "version": 7,
                "window": WINDOW,
                "seeds": len(SEEDS),
                "features": "own_baseline+phases",
                "judges_used": False,
            }
        )
        for model_name, row in summary.iterrows():
            mlflow.log_metrics({f"{model_name}_{k}": v for k, v in row.items()})
        mlflow.log_metric("bilstm_gain_worn", gain)
        mlflow.log_artifact(str(OUT_FILE))

    print("\nmean over the 4 rounds (v7, in flights):")
    print(summary.round(3))
    verdict = "goes forward" if gain >= 0.10 else "does not go forward"
    print(f"\nBiLSTM worn-flight error is {gain:.1%} lower than boosting -> {verdict}")


if __name__ == "__main__":
    main()
