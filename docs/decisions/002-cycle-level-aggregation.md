# 002: Start with one row per flight; choose the final level of detail by a test in Phase 3

- **Status:** accepted (starting point; final choice in Phase 3)
- **Date:** 2026-12-01

## Situation

Each engine records 18 measurements (4 flight conditions in `W`, 14 sensors in `X_s`)
once per second, from take-off to landing. A flight lasts hours, so each flight has
thousands of rows, and the 9 usable files hold tens of millions of rows (about 29 GB unpacked).

Three facts shape the decision:

1. **Wear is slow.** It shows from flight to flight, not from second to second. Inside one
   flight, most movement in the numbers comes from climb, cruise and descent, not from wear.
2. **The real amount of information is the number of engines (99), not the number of rows.**
   Keeping every second adds rows, but not new engines.
3. **AeroWatch retrains by itself**, about 5 to 6 times during the replay, on a free cloud
   machine with normal processors and no graphics card. Training must take minutes, not hours.

## Decision

**Start** by summarising each flight into one row per engine per flight.
For each of the 18 measurements we keep four numbers:

| Summary | What it captures |
|---|---|
| mean | the typical level during the flight |
| standard deviation | how much it moved up and down |
| min | its quietest moment |
| max | its hardest moment (for example full climb) |

That is 18 × 4 = 72 numbers per flight. The whole dataset becomes 7,473 rows
(one per flight), and each engine becomes a sequence of 60 to 100 rows.

**The final level of detail is decided in Phase 3 by a test, not by a guess.**
We train the same simple model on three versions of the data and compare them on
engines the model has never seen:

| Version | Rows per flight |
|---|---|
| one summary per flight (this decision) | 1 |
| one summary per flight part (climb, cruise, descent, found from altitude) | 3 |
| one reading every minute | about one per minute of flight |

For each version we record the error on unseen engines and the training time on a
normal processor. **We keep the cheapest version whose error is close to the best one**,
and update this record with the numbers and the result.

## Evidence

- **Same approach on the same dataset.** Cohen et al. (IJPHM, fault prognosis of turbofan
  engines) note that N-CMAPSS has over 63 million timestamps that must be reduced, and make
  predictions on a per-cycle (per-flight) basis, as DeVol et al. (2nd place, PHM 2021 Data
  Challenge) did. They summarise each flight with statistics of every signal (mean, standard
  deviation, minimum, quartiles, maximum).
- **The classic benchmark is already one row per flight.** NASA's original C-MAPSS dataset
  (Saxena et al., 2008), the most used dataset in this field, stores one snapshot per flight,
  with about 100 training engines in its main subset. Many published RUL models are trained on it.
- **The finer alternative also works.** The PHM 2021 winner (Lövberg) kept one reading every
  10 seconds. It keeps more detail inside each flight but needs much more computing power.

## Alternatives considered

| Option | Why not chosen as the start |
|---|---|
| every second (raw data) | far too big and slow for our machines; mostly repeats climb, cruise and descent |
| one reading every 10 seconds (PHM 2021 winner) | roughly hundreds of times more data than one row per flight; needs a more complex model that reads very long sequences; too slow for automatic retraining on a free machine without a graphics card. Remains the fallback if all three tested versions are weak |
| one row per flight ✅ | small and fast, matches the slow nature of wear, proven on this dataset, and close to how airlines track engines (a short snapshot per flight) |

## Consequences

- **Gained:** training in minutes on a laptop or the free cloud machine; a simple pipeline;
  drift is measured on 72 numbers per flight instead of millions of raw rows.
- **Lost:** the shape of each flight, for example how fast a temperature rises during climb.
  Standard deviation, min and max keep part of it, not all. The Phase 3 test checks whether
  this loss matters.
- **Risk: only 99 engines.** A large model could memorise the training engines. We start
  with a simple model, keep the deep model small, judge only on engines never used for
  training, and fall back to finer detail if results are weak.
- **Already built:** the exploration version of the summary is `data/processed/flights.parquet`
  (made in `experiments/`). The production version is written in `src/aerowatch/features/`
  in Phase 2, with tests.
- Which extra per-flight columns to add (for example flight type or flight length) is decided
  in Phases 2 and 3, not here.
