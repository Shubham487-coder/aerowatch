# Model research log: what we tried, what worked, and why

This page summarises every modelling study behind AeroWatch's RUL model (experiments 13–31),
so each decision can be traced to evidence. Details: the scripts in `experiments/`, the result
files in `docs/data/`, the MLflow experiments, and decision records 003–006.

Errors are RMSE in flights against the real RUL, on engines the model did not learn from.
"Worn flights" = flights after wear began (where maintenance decisions are made).

## Results at a glance

Tested on NASA's own 39 test engines, which the model never learned from, replayed week by week as in real use, with the
model retraining whenever a new kind of engine was learned, against each engine's real remaining
life. "±" is half the width of the range.

1. **Usually about 3 flights off.** Half of all predictions are within 2.6 flights of the truth;
   70% are within 5 flights.
2. **Very precise near the end:**

   | Flights left | Typical miss | Range |
      |---|---|---|
   | 10 or fewer | under 1 flight | about ±4 flights |
   | 11–20 | about 2 flights | about ±5 flights |
   | 21–40 | about 4 flights | about ±9 flights |
   | 41–60 | about 6 flights | about ±13 flights |

3. **Honest ranges.** The range is right 8 times out of 10, exactly as promised; about ±8 flights
   overall, much tighter near the end.
4. **No systematic lean.** On average, predictions are only 0.6 flights too high.
5. **Learning in steps works.** Once a new kind of engine has been learned, new engines of that kind
   are predicted almost as well as if the system had known everything: within 20% in all 7 stages.
6. **Honest when it can't be precise.** With more than about 60 flights left, the system says
   "early wear: more than about 60 flights left" instead of a misleading number (1.5% of predictions).
7. **For comparison with research:** RMSE 5.7 flights (4.8 with 40 or fewer left). Recent published
   benchmarks report about 8.2–8.6 on easier setups, so this is not a direct ranking.

Limitations and the full evidence are in sections 5 and 6 below and in decision record 006.

## Why gradient boosting

The final model is gradient boosting: three of them, for low, middle and high. It was not chosen by
habit; it won every fair test:

| Challenger                                          | Result on unseen engines       |
|-----------------------------------------------------|--------------------------------|
| BiLSTM (neural network on recent flights)           | 26% worse                      |
| boosting on every moment (3 million rows)           | about the same, slightly worse |
| flight encoder (neural network on each flight)      | much worse                     |
| winner-style CNN (even after fixing its weaknesses) | 19–28% worse                   |
| CNN + boosting blended                              | no gain                        |
| several boosting models averaged                    | no gain                        |

Why boosting wins here:

- **Our data is a table:** one row per flight, about 170 meaningful numbers. Boosting is the
  strongest standard tool for tables.
- **Our data is small:** about 45–60 engines. Neural networks need much more, and with little data
  they memorise.
- **It is fast** (about a second to train), **steady** (the same result every time), and **handles
  missing values** by itself.
- **It learns combinations** ("hot and rising fast means few flights left") without us spelling
  them out.

## How we tested (the rules behind every number)

- **Only the 9 NASA files.** 60 training engines; 39 judge engines kept untouched until one final
  exam (experiment 31).
- **Tests as the system runs:** model versions v1–v7, each learning only from the training engines
  it knows (8 → 60), rounds by engine (never the same engine in learning and test).
- **Pass lines and choices fixed before running.** A new idea stays only if it clearly helps
  (usually ≥ 3% lower worn-flight error; ≥ 10% for a more complex model).
- **Development vs confirmation:** tuning is judged on development engines; the final comparison
  is made once on engines no choice was based on.

## 1. The healthy-engine model (Phase 2, decision 003)

Sensors mostly show what the flight is doing (climb, cruise, descent), and only a little wear.
A model of "what a healthy engine should read" turns raw readings into residuals
(actual − expected).

| Study                                                                 | Result                                                                                                                                                              | Decision                                   |
|-----------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------|
| 13: 4 options (moments or flight averages × simple curve or boosting) | moments + simple curve removed about 99% of the flight effect; made wear clearest (healthy-vs-worn 0.956, rises with true wear 0.988; raw sensors 0.880 / 0.926)    | per second (every 10th), simple curve fit  |
| 14: as in the real run, v1–v7, 80/20 by engine                        | every version passed (v1 0.959 / 0.986 … v7 0.946 / 0.955)                                                                                                          | confirmed                                  |
| 14B, 15–17: judge test (once) and diagnosis                           | 5 of 7 stages passed; on the failing engines the residuals still followed true wear (5–8 of 14 sensors); the simple linear marking reader failed on rare wear mixes | model kept; lesson passed to the RUL model |

## 2. The RUL target (decision 004)

| Contestant (study 18)                     | All flights | Worn flights |
|-------------------------------------------|-------------|--------------|
| calendar guess, no sensors                | 13.91       | 13.57        |
| average RUL per flight number, no sensors | 13.39       | 12.80        |
| boosting, real RUL                        | 8.86        | 7.04         |
| boosting, piece-wise label                | 11.85       | 7.01         |

The sensors halve the error. The piece-wise label (common in the literature) gave no gain here:
the flight number already covers the healthy part. Decision: train on the real RUL.

## 3. The 3-value model and honest ranges (decision 005)

| Study                                                                    | Result                                                                                                          |
|--------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| 19: quantile boosting (low / middle / high), 8 settings, v1–v7           | ranges overconfident at every version: only 47–56% of real RULs inside (target 80%)                             |
| 20–21: calibration (conformalized quantile regression, groups by engine) | coverage 0.86 (all) / 0.91 (worn), every version ≥ 0.84; 5 groups gave ranges about 2 flights narrower than 3   |
| 20: research ideas (calibrated)                                          | own baseline 6.27 → 6.06; flight phases → 6.07; both → **5.95**; ensemble of 3 boosting models → 5.99 (no gain) |

### Highlight: honest ranges with engine-held-out calibration

**Problem.** Quantile models learn "how wrong could I be?" from engines they have partly memorised,
so on new engines their low–high range was far too narrow (about half the real RULs inside instead
of 80%).

**Method** (conformalized quantile regression, Romano, Patterson & Candès 2019, applied by engine):

1. Split the engines the current version knows into 5 groups.
2. Each group takes a turn as "held aside": low and high are trained on the other 4 groups and
   predict the held-aside engines, which behave like new engines.
3. For every held-aside flight, record how far the true RUL fell outside the range (0 if inside).
4. The margin that would have caught 80% of these misses is added to both ends of every future
   range. The best guess (middle) is unchanged.

**Why by engine, not by flight:** flights of the same engine are alike; holding aside single
flights would let the model see the rest of that engine and make the margin too small.

**Result:** each version measures its own margin (about 3–4 flights each side). Measured only on
training engines, it held up on the untouched judge engines: **89% coverage** for an 80% target
(experiment 31), against about 50% without it.

## 4. Can more detail or a neural network do better? (studies 22–29)

| Study | Approach                                                                     | Result                                                                                                | Decision                                                                                         |
|-------|------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| 22    | BiLSTM on the last 20 flight rows                                            | 9.05 vs boosting 7.16 (26.5% worse)                                                                   | dropped                                                                                          |
| 24    | every 10th-second moment as a row for boosting (about 3 million rows)        | 7.39 vs 7.21 (about the same)                                                                         | dropped                                                                                          |
| 24    | flight encoder: a neural network reads each flight's moments                 | 10.26 vs 7.21                                                                                         | dropped                                                                                          |
| 25    | winner-style dilated CNN on recent moments (window 4,096, networks averaged) | on 9 validation engines it looked 35–40% better than boosting                                         | —                                                                                                |
| 25    | the same with 5 networks instead of 3                                        | 5.19 instead of 4.82: the earlier figure was partly seed luck                                         | warning sign                                                                                     |
| 26    | fair test of the frozen CNN on 4 rounds of untouched engines                 | **9.22 vs 7.21 (28% worse)**                                                                          | the validation gain came from picking each network's best epoch on a small, noisy validation set |
| 28    | diagnosis: own baseline on the input; + age and history; + weight averaging  | 9.17 → 8.60 → **8.12**; averaging 10.70; boosting 6.82; training error about 5 vs test 8 (memorising) | real weaknesses found and fixed, still 19% worse                                                 |
| 29    | blend CNN + boosting (weight chosen on development rounds)                   | best CNN share 0–10%; no gain                                                                         | dropped                                                                                          |
| 27    | smoothing each engine's predictions over its last flights                    | −0.8% (slightly worse); errors are whole-life biases, not flight-to-flight noise                      | dropped                                                                                          |

**Why more detail did not help:** wear changes slowly from flight to flight, not within a flight,
so flight summaries keep the wear information; extra detail mainly lets a model memorise each
training engine's quirks. The real limit is the number of engines per kind of wear (for example
only 6 fan engines), not the time resolution.

## 5. Where the error comes from (study 23)

- By kind of wear: fan 12.6 (6 engines), LPT 8.1 (predicted too late on average, +3.7),
  all parts 7.2, HPT 6.7, HPT+LPT 4.8, LPC+HPC 3.7, HPC 3.3.
- By life stage: healthy 11.7; worn with more than 40 flights left 10.0; 21–40 left 7.2;
  **20 or fewer left 4.6**.
- The worst engines carry a whole-life bias (for example +18 or −15 flights): the model sees
  that an engine is wearing but misjudges how fast.

## 6. The final result: real time, week by week, on the judges (studies 31–34, decision 006)

Every calendar flight predicted by the model version in use that week, learning only from
training engines finished by then; versions promoted in the weeks found by the Phase 1 replay.
First look (study 31) with one calibration margin; the margin was then refined per predicted life
stage on training engines only (study 33) and the judge run repeated once (study 34). Both looks
are disclosed in decision record 006; the best guess is identical in both.

| Judge engines, worn flights                                                  | Final result                                                           |
|------------------------------------------------------------------------------|------------------------------------------------------------------------|
| error (RMSE)                                                                 | **5.72** flights                                                       |
| typical miss (median)                                                        | **2.6** flights; 70% within 5 flights                                  |
| error with 40 or fewer flights left                                          | **4.77**                                                               |
| with 1–10 flights left                                                       | typical miss **0.67**; 95% within 5; range **7.6** wide, coverage 0.82 |
| coverage of the low–high range                                               | **0.80** (target 0.80)                                                 |
| range width                                                                  | 15.5 flights                                                           |
| accuracy goal (each stage within 20% of the model that knows all 60 engines) | **met in 7 of 7 stages**                                               |

- Training engines predicted **before their kind of wear was learned**: 11.5 flights, coverage
  0.59 — the measured cost of a new kind, which the drift alarm and retraining exist to fix.
- Limitations: the start stage's range is too narrow (coverage 0.41; predicted by v1 with only
  8 engines); one judge engine with a rare wear mix (DS08a-009/12) is predicted 11 flights too
  late.
- Published comparison (different setups, so no direct ranking): a recent uncertainty benchmark
  on 5 of the 9 subsets with a capped target reports about 8.2–8.6 flights on its test engines.

## Lessons

1. Remove the flight's effect before anything else; it is what makes wear visible.
2. Test the way the system runs (versions, time order), not only with mixed-up splits.
3. Quantile models are overconfident on new engines; calibrate on held-aside engines.
4. A small, noisy validation set plus "best epoch" selection can make a model look far better than
   it is; always confirm on untouched engines.
5. More data detail is not more information: the limit was engines per kind of wear.
6. Simple, well-engineered models (gradient boosting on good features) can beat deep networks on
   small datasets; the deep network's failure was diagnosed, not assumed.

## Short answers for interviews

- **Why gradient boosting and not deep learning?** Four deep or sequence approaches were tested
  fairly against it (BiLSTM, flight encoder, winner-style dilated CNN, moment-level models); all
  were worse on unseen engines. The CNN looked 35% better on a small validation set but was 28%
  worse on untouched engines; diagnosis showed it memorised training engines.
- **Why not use the raw high-frequency data?** We did, three ways; flight summaries were as good
  or better, because wear changes between flights, not within them.
- **How honest are the uncertainty ranges?** Calibrated on held-aside engines, with a margin per
  predicted life stage: 0.80 coverage on the judge engines for an 80% target; about ±4 flights when
  10 or fewer flights are left.
- **What is the real accuracy?** Typical miss 2.6 flights (RMSE 5.7) on worn flights, under 1
  flight with 10 or fewer left, in a week-by-week replay with retraining, on engines never used for
  training.

## Experiment 35: from experiment to project code

The final model was moved into the project code (`features/phases.py`, `features/own_baseline.py`,
`features/build.py`, `models/rul.py`) and rerun week by week on the real data.

- **Reproduced exactly:** all 6,905 predictions match experiment 34 to the last digit (low, middle,
  high, early wear, version).
- **Fallback rule:** requiring 100 held-aside flights per stage instead of 20 changed almost nothing
  on the training engines (v1 width 11.49 → 11.44), so the rule, fixed in advance, kept 20.
  Decided on training engines only; the judges were not used.
- **Comparison measures** (judges, all flights): RMSE 6.58, NASA score 0.67, PHM 2021 challenge
  score 3.63. Per file, RMSE ranges from 4.46 (DS02-006) to 8.73 (DS07).
- **Released:** version v7 (all 60 training engines) is in the MLflow model registry as
  `aerowatch-rul@champion` (`scripts/register_model.py`).
