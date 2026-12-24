# 004 — RUL target: raw RUL, not the piece-wise label

Status: accepted (Phase 3). Evidence: `experiments/18_baselines.py`, `docs/data/baselines.csv`,
MLflow experiment `rul-baselines`.

## Test

60 training engines, 5 rounds by engine (every stage in every round, seed 42). Per round the
healthy-engine model learns from the 48 learning engines only; models learn on the 48 and predict
the 12 unseen engines. Scored against the real RUL (RMSE in flights). Judges not used.

| Contestant                             | RMSE all flights | RMSE worn flights |
|----------------------------------------|------------------|-------------------|
| calendar guess (no sensors)            | 13.91            | 13.57             |
| average per flight number (no sensors) | 13.39            | 12.80             |
| gradient boosting, raw RUL             | 8.86             | 7.04              |
| gradient boosting, piece-wise label    | 11.85            | 7.01              |

## Decision

Train on the raw RUL. The piece-wise label gives no gain on worn flights (7.01 vs 7.04) and is
worse on all flights (11.85 vs 8.86), so by the rule fixed in advance it is not used. Likely
reason: the flight number is an input, so on healthy flights the model falls back on the typical
RUL for that flight number instead of being confused. `rul_label` stays in the code (tested) for
later models. The sensors clearly help: boosting halves the error on worn flights compared with
the no-sensor guesses.
Valid for gradient boosting (the planned final model); re-check if the model family changes
(e.g. a BiLSTM).
