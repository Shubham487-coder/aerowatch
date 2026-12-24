"""Experiment 26: the fair test: frozen dilated CNN (experiment 25) vs gradient boosting.

Version 7 (all 60 training engines), the same 4 rounds by engine as experiments 19-24 (seed 42).
The test engines of each round were never used for any choice. Per round:
- CNN: 5 networks (seeds) averaged; early stopping on 20% of the round's learning engines only
- boosting: decision 005 model, trained on all the round's learning engines
Scored on the round's test engines, worn flights. Judges are not used.
Rule, fixed in advance: the CNN replaces boosting if its worn-flight RMSE is at least 10% lower.
"""

import importlib.util
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from aerowatch.features.condition_norm import HealthyEngineModel

spec = importlib.util.spec_from_file_location(
    "winner_cnn", Path(__file__).with_name("25_winner_cnn.py")
)
cnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cnn)

OUT_FILE = Path("docs/data/cnn_fair_test.csv")
SEED = 42
N_FOLDS = 4
VAL_SHARE = 0.2
END_OF_LIFE = 40
FROZEN = {
    **cnn.BASE_CONFIG,
    "window": 4096,
    "levels": 9,
    "learning_rate": 3e-4,
    "dropout": 0.3,
    "weight_decay": 1e-3,
    "width": 64,
    "seeds": 5,
}


def main() -> None:
    print(f"device: {cnn.DEVICE}, frozen config: {FROZEN}")
    moments = pd.read_parquet(cnn.MOMENTS_FILE, filters=[("split", "==", "dev")])
    moments["new_flight"] = (moments["t"] == 0).astype(np.float32)
    known = moments.groupby("engine", as_index=False)[["file", "unit", "stage"]].first()
    kinds = pd.read_csv(cnn.SCHEDULE_FILE).groupby("engine")["failure_type"].first()

    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    parts = []
    for fold, (learn_idx, test_idx) in enumerate(folds.split(known, known["stage"]), start=1):
        learn_engines = known.loc[learn_idx, "engine"].to_numpy()
        test_engines = known.loc[test_idx, "engine"].to_numpy()
        rng = np.random.default_rng(SEED + fold)
        val_engines = rng.choice(
            learn_engines, size=int(VAL_SHARE * len(learn_engines)), replace=False
        )
        train_engines = np.array([e for e in learn_engines if e not in set(val_engines)])

        healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(set(learn_engines))])
        residuals = healthy.residuals(moments)
        learn_rows = residuals[residuals["engine"].isin(set(learn_engines))]
        mean = learn_rows[cnn.CHANNELS].mean()
        std = learn_rows[cnn.CHANNELS].std().replace(0, 1.0)
        series = cnn.engine_series(residuals, mean, std)

        picks = cnn.worn_flights(series, test_engines)
        outputs = []
        for seed in range(FROZEN["seeds"]):
            print(f"round {fold}, network {seed + 1}/{FROZEN['seeds']}")
            model = cnn.train(
                series,
                train_engines,
                val_engines,
                FROZEN,
                seed,
                cnn.MAX_EPOCHS,
                cnn.PATIENCE,
                log_prefix=None,
            )
            outputs.append(cnn.predict(model, series, picks, FROZEN["window"]))
            del model
            torch.cuda.empty_cache()
        values = np.sort(np.mean(outputs, axis=0), axis=1)
        cnn_part = pd.DataFrame(
            {
                "engine": [e for e, _ in picks],
                "cycle": [i + 1 for _, i in picks],
                "cnn_low": values[:, 0],
                "cnn": values[:, 1],
                "cnn_high": values[:, 2],
            }
        )

        _, boosted = cnn.boosting_reference(residuals, known, learn_engines, test_engines)
        part = boosted[["engine", "cycle", "rul", "boosting"]].merge(
            cnn_part, on=["engine", "cycle"]
        )
        part["fold"] = fold
        parts.append(part)
        print(f"round {fold} done: {len(part)} worn test flights")

    results = pd.concat(parts, ignore_index=True)
    results["kind"] = results["engine"].map(kinds)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.round(3).to_csv(OUT_FILE, index=False)

    end = results["rul"] <= END_OF_LIFE
    summary = pd.DataFrame(
        {
            name: {
                "rmse_worn": cnn.rmse(results[name] - results["rul"]),
                "rmse_end": cnn.rmse((results[name] - results["rul"])[end]),
            }
            for name in ("boosting", "cnn")
        }
    ).T
    coverage = float(
        ((results["rul"] >= results["cnn_low"]) & (results["rul"] <= results["cnn_high"])).mean()
    )
    by_kind = results.groupby("kind").apply(
        lambda g: pd.Series({name: cnn.rmse(g[name] - g["rul"]) for name in ("boosting", "cnn")})
    )
    by_round = results.groupby("fold").apply(
        lambda g: pd.Series({name: cnn.rmse(g[name] - g["rul"]) for name in ("boosting", "cnn")})
    )
    gain = 1 - summary.loc["cnn", "rmse_worn"] / summary.loc["boosting", "rmse_worn"]

    mlflow.set_tracking_uri(cnn.TRACKING_URI)
    mlflow.set_experiment(cnn.EXPERIMENT)
    with mlflow.start_run(run_name="fair test: frozen CNN vs boosting (v7, 4 rounds)"):
        mlflow.log_params({**FROZEN, "test": "v7, 4 rounds, test engines", "judges_used": False})
        mlflow.log_metrics(
            {
                "boosting_rmse_worn": summary.loc["boosting", "rmse_worn"],
                "cnn_rmse_worn": summary.loc["cnn", "rmse_worn"],
                "boosting_rmse_end": summary.loc["boosting", "rmse_end"],
                "cnn_rmse_end": summary.loc["cnn", "rmse_end"],
                "cnn_raw_coverage": coverage,
                "cnn_gain_worn": gain,
            }
        )
        mlflow.log_artifact(str(OUT_FILE))

    print("\ntest engines, 4 rounds (in flights, against the real RUL):")
    print(summary.round(2))
    print(f"CNN raw coverage (before calibration): {coverage:.2f}")
    print("\nby round:")
    print(by_round.round(2))
    print("\nby kind of wear:")
    print(by_kind.round(2))
    verdict = "replaces boosting" if gain >= 0.10 else "does not replace boosting"
    print(f"\nCNN worn-flight error is {gain:.1%} lower than boosting -> {verdict}")


if __name__ == "__main__":
    main()
