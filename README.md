# AeroWatch

AeroWatch predicts how many flights each aircraft engine has left (remaining useful life, RUL)
and keeps that prediction trustworthy on its own: when the world changes (new routes, new kinds
of engine wear), it notices, retrains, proves the new model is better and switches, with no human
in the loop. Built on NASA's N-CMAPSS turbofan engine dataset.

## Status

- **Phase 0 (done):** project setup, checks, CI.
- **Phase 1 (done):** data understood and documented; drift plan designed and tested.
  A replay test of the drift alarm over a 113-week calendar caught **6 out of 6** planned changes,
  each exactly once, with no false alarm in the quiet start
  (see [docs/drift_scenario.md](docs/drift_scenario.md)).
- **Phase 2 (done):** data pipeline and features: healthy-engine model, one row per flight,
  wear trends, flight phases and each engine's own baseline.
- **Phase 3 (done):** RUL model chosen, tested week by week, and released in the MLflow model
  registry as `aerowatch-rul@champion`.
- **Next:** Phase 4, a FastAPI service with Pydantic-checked inputs and outputs.

## Results at a glance

Tested on NASA's own 39 test engines, which the model never learned from, replayed week by week as
in real use, with the model retraining whenever a new kind of engine was learned, against each
engine's real remaining life. "±" is half the width of the range.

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
7. **For comparison with research:** on all test-engine flights, RMSE 6.6 flights and PHM 2021
   challenge score 3.63, from a week-by-week replay with retraining.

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

**Reproduce:** start MLflow with `make up`, then `make evaluate` (the week-by-week test, about
20 minutes; writes `docs/data/project_code_check.csv`) and `make train` (teaches the final version
and registers it as `aerowatch-rul@champion`). Without `make`, run the commands from the `Makefile`
directly with `uv run`.

## Data

NASA N-CMAPSS: realistic simulated engines, each flown from new until failure through real recorded
flight conditions. 9 of the 10 files are used (DS08d is damaged).

**99 engines, 7,473 flights**

| Flight type    | Training engines | Test engines (judge set) |
|----------------|------------------|--------------------------|
| Short (1–3 h)  | 14               | 13                       |
| Medium (3–5 h) | 19               | 14                       |
| Long (> 5 h)   | 27               | 12                       |
| **Total**      | **60**           | **39**                   |

The test engines are never trained on. Engine lives are 60–100 flights (NASA sped up the ageing).

## Documents

- [Data dictionary](docs/data/dictionary.md): every measurement, its meaning, unit and range
- [Drift scenario](docs/drift_scenario.md): the 6 drifts, the calendar, the alarm design and results
- [Decisions](docs/decisions/): why N-CMAPSS (001), why one row per flight (002), the healthy-engine
  model (003), the RUL target (004), the final RUL model (005), the real-time evaluation (006)
- [Model research](docs/model_research.md): every model tried, how it was tested, and what we learned
