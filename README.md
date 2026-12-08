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
- **Next:** Phase 2, the data pipeline and the healthy-engine model.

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
- [Decisions](docs/decisions/): why N-CMAPSS (001), why one row per flight (002)
