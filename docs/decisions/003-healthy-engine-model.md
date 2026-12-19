# 003 — Healthy-engine model (condition normalisation)

Status: accepted (Phase 2).
Evidence: `experiments/13_healthy_model_choice.py` to `experiments/17_failing_judges_why.py`,
and the CSV files in `docs/data/` named below.

## Context

Raw sensor values mostly show what the flight is doing (climb, cruise, descent), and only a
little how worn the engine is. A healthy-engine model predicts what each of the 14 sensors
should read for a healthy engine under the current flight conditions (altitude, Mach, throttle,
inlet temperature). Residual = actual − predicted. Residuals feed both the RUL model and the
drift alarm.

## Which flights count as healthy

Flights with `health_state = 1`, only from training engines that have finished and that the
current model version knows (version 1: the 8 `initial_training` engines). The label is part of
an engine's answers, like RUL, which arrive when the engine is removed. It is never used to learn
from judge engines, and never as an input for an engine that is still flying.

Label check on all 99 engines (`docs/data/healthy_phase.csv`): one label per flight; healthy
flights always come first and wear never reverses. Healthy phase: 14 to 37 flights (typical
21–22, about the first third of life). The earlier rule "first 15 flights" would have included
a worn flight (DS08a-009 engine 6 has 14). Version 1 learns from 135 healthy flights (8 engines).

## Options compared (experiment 13)

Four options: per second (every 10th second) or per flight (flight averages), times a simple
curve fit or gradient boosting. Learned on the 8 version-1 engines, checked on the 4 quiet-start
engines (unseen engines, known flight type).

Flight effect removed, on healthy flights (`docs/data/healthy_model_choice.csv`):

| Option                         | Sensors passing | Flight effect left (median) | Learn time |
|--------------------------------|-----------------|-----------------------------|------------|
| per second + simple curve fit  | 14/14           | 0.9%                        | 0.1 s      |
| per second + gradient boosting | 14/14           | 1.7%                        | 19.4 s     |
| per flight + simple curve fit  | 14/14           | 7.8%                        | 0.0 s      |
| per flight + gradient boosting | 9/14            | 30%                         | 2.5 s      |

Correction: the first version of this test used the correlation between residual and flight
conditions. Correlation ignores size, so it favoured the option that left 30% of the flight
effect. It was replaced by the size of the part still tied to the flight before choosing.

Main test, does wear become visible (`docs/data/healthy_model_wear_test.csv`): a simple wear
reader learns healthy-vs-worn from 3 check engines and is tested on the 4th (4 rounds).
`whether` = how often a worn flight ranks above a healthy one; `how much` = rank correlation of
the wear signal with true wear (change in the hidden health values T since the engine's first
flight; answer key, grading only).

| Option                         | whether | how much |
|--------------------------------|---------|----------|
| raw sensors, no model          | 0.880   | 0.926    |
| per second + simple curve fit  | 0.956   | 0.988    |
| per second + gradient boosting | 0.932   | 0.976    |
| per flight + simple curve fit  | 0.935   | 0.969    |
| per flight + gradient boosting | 0.868   | 0.924    |

## Decision

Per second (every 10th second), simple curve fit: the 4 flight conditions are scaled, then
squares and pairwise products are made (and scaled again), then a ridge fit gives one output per
sensor. It removes the most flight effect, makes wear clearest, learns in about 0.1 s (it is
relearned at every model version), is easy to explain, and, being per second, also gives the
spread, lowest and highest residual within each flight. Flight type is not needed as an input.

## Test as in the real run (experiment 14, part A)

For each version v1–v7, the known training engines are split 80/20 per stage (seed 42). The
healthy-engine model and the wear reader learn on the 80%; the 20% are new engines. Pass lines,
fixed before running: mean `whether` ≥ 0.90 and mean `how much` ≥ 0.95.
All versions pass, from v1 (0.959 / 0.986) to v7 (0.947 / 0.954); worst new engine
0.891 / 0.911 (`docs/data/healthy_model_operational_test.csv`).

## Judge-engine test (experiment 14, part B; design frozen, pass lines fixed before running)

Each stage's judge engines are scored by the first version that knows all of that stage's
training engines, both models learning from all of them (`docs/data/healthy_model_judge_test.csv`).

| Stage            | Engines | whether mean (worst) | how much mean (worst) | Pass |
|------------------|---------|----------------------|-----------------------|------|
| start            | 6       | 0.989 (0.976)        | 0.991 (0.988)         | yes  |
| drift1 medium    | 4       | 0.992 (0.986)        | 0.985 (0.980)         | yes  |
| drift2 short     | 7       | 0.984 (0.969)        | 0.977 (0.954)         | yes  |
| drift3 HPC       | 4       | 0.960 (0.901)        | 0.962 (0.936)         | yes  |
| drift4 LPC+HPC   | 4       | 0.910 (0.826)        | 0.820 (0.405)         | no   |
| drift5 fan       | 4       | 0.954 (0.925)        | 0.968 (0.954)         | yes  |
| drift6 all parts | 10      | 0.856 (0.393)        | 0.672 (−0.596)        | no   |
| all 39           | 39      | 0.940 (0.393)        | 0.883 (−0.596)        | no   |

Reported as is; the design was not changed after seeing it.

## Diagnosis of the judge failures (experiments 15–17, design unchanged)

- On training engines the two failing stages pass: LPC+HPC 0.977 / 0.977, all parts
  0.948 / 0.947 (`docs/data/hard_stages_check.csv`).
- Plain facts (flight type, life, healthy flights) do not separate the 3 failing judge engines
  (DS06/7, DS08a-009/12, DS08c-008/7) from passing ones.
- The residuals of all 14 judge engines of these stages follow true wear on their own
  (5–8 of 14 sensors with |rank correlation| ≥ 0.8; T50 0.93–0.99 for all but one passing
  engine), including the 3 failing ones.
- Conclusion: the healthy-engine model works. The failure came from the single straight-line
  wear reader used for marking. The failing engines mostly have wear mixes that are rare among
  their stage's training engines (LPC-heavy, HPT-heavy, fan-heavy).
- The judges were looked at for diagnosis only; no design choice was changed.

## Consequences and open points

- Phase 3: the RUL model must read wear correctly for unusual wear mixes within a stage
  (a single straight-line rule cannot). Watch DS06/7, DS08a-009/12 and DS08c-008/7.
- Proof test 4 (per-engine baseline) is not needed for the choice; run only if Phase 3 shows
  engine-to-engine offsets hurting.
- A numerical warning ("ill-conditioned matrix") can appear in the ridge fit; harmless for the
  results, handled in `src/aerowatch/features/condition_norm.py`.
- Re-run `experiments/11_drift_residuals.py` with this model when the real alarm is built
  (Phase 7).

## Code check

`src/aerowatch/features/condition_norm.py` (`HealthyEngineModel`) implements this model.
Unit tests: `tests/unit/test_condition_norm.py` (7 passed). Real-data check: experiment 14
part A re-run with this class gives the same scores (v1 0.959 / 0.986 … v7 0.946 / 0.955;
last-digit differences from float32 residuals).
