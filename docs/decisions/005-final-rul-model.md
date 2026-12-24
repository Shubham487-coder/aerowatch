# 005 — Final RUL model: calibrated gradient boosting with low / middle / high

Status: accepted (Phase 3), before the judge test.
Evidence: `experiments/19_final_boosting.py` to `experiments/22_bilstm_screening.py`,
`docs/data/final_model_cv*.csv`, `docs/data/model_improvements*.csv`,
`docs/data/calibration_tighter*.csv`, `docs/data/bilstm_screening.csv`,
MLflow experiment `rul-model`.

## How everything was tested
As in the real run: for each model version v1–v7, only the training engines that version knows,
4 rounds by engine (every stage in every round, seed 42). Per round the healthy-engine model and
the RUL model learn on the learning engines; the unseen engines are scored against the real RUL.
Judges were not used.

## Findings
1. **Uncalibrated ranges were overconfident** (experiment 19): with every one of 8 boosting
   settings, only about 47–56% of real RULs fell between low and high (target 80%), at every
   version. No setting passed the coverage rule.
2. **Calibration fixes it** (conformalized quantile regression): inside the learning engines,
   rounds by engine measure how far the range misses; the final range is widened by the amount
   that catches 80%. With 3 groups coverage became about 0.93 (too careful, experiment 20); with
   5 groups 0.86 (all flights) / 0.91 (worn flights), every version at least 0.84 (experiment 21).
3. **Research ideas** (experiment 20, all calibrated, averaged over versions):

   | Variant | RMSE worn | RMSE ≤40 left | Honest width worn |
   |---|---|---|---|
   | base | 6.27 | 5.26 | 20.8 |
   | + own baseline (residual minus the engine's own first 10 flights) | 6.06 | 5.19 | 20.6 |
   | + flight phases (climb / cruise / descent residual means) | 6.07 | 5.14 | 20.5 |
   | + both | **5.95** | **5.13** | **20.3** |
   | + both + ensemble of 3 | 5.99 | 5.27 | 21.0 |

   Own baseline and phases each help a little and most together; the ensemble does not help.
4. **BiLSTM screening** (experiment 22, version 7, same features, last 20 flights, 3 seeds
   averaged): RMSE on worn flights 9.05 against 7.16 for boosting (26.5% worse). Rule fixed in
   advance: the BiLSTM goes forward only if at least 10% better. It does not.

## Decision
Gradient boosting (scikit-learn HistGradientBoostingRegressor, quantile loss), one model each for
the 10th, 50th and 90th percentile; 31 leaves, minimum 10 flights per leaf, learning rate 0.1,
200 iterations. Features: the flight table plus own baseline plus flight phases. Range calibrated
with 5 groups by engine. Target: the real RUL (decision 004). At every new version the model is
relearned and recalibrated on all engines that version knows.

Scores (averaged over v1–v7, experiment 21): RMSE 7.71 all flights, 5.95 worn flights, 5.13 with
40 or fewer flights left; coverage 0.86 all / 0.91 worn (every version at least 0.84); honest width
18.6 flights on worn flights, 16.6 with 40 or fewer left.

## Comparison with published work
Published N-CMAPSS results use different setups, so no direct ranking. The closest uncertainty
benchmark (Basora et al. 2023: 5 of 9 subsets, capped target, deep networks) reports test RMSE
about 8.2–8.6 flights. Ours is 7.7 on all flights, on all 9 subsets, against the real RUL.

## Open points
- Ranges are honest but still about 17 flights wide near the end of life; narrower honest ranges
  need a more accurate model.
- Judge test next (experiment 23): each stage's judges graded by the version that knows the stage,
  including the accuracy goal (at most 20% worse than the model that knows all 60 engines) and the
  3 engines to watch (DS06/7, DS08a-009/12, DS08c-008/7).
