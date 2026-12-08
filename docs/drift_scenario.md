# Drift scenario

How AeroWatch's world changes during the replay, and how the system notices it.
Everything here comes from the 9 NASA N-CMAPSS files: no synthetic data, no other sources.
The numbers come from the scripts in `experiments/` and are saved in `docs/data/`.

## 1. The goal

During the replay, the world changes **6 times**. Every change triggers the **full pipeline** once:
alarm → wait for the answers → retrain → fair comparison → shadow → promote.
One success could be luck; six show the loop is solid.

**The system remembers.** Every new model learns from everything seen so far. A kind of engine
the model already knows does not cause an alarm. So each drift brings something truly new:
a new **flight type** or a new **failure type** (which engine part wears).

## 2. The stages

Every engine has a flight type (short, medium, long) and a failure type, measured per engine
from the true health values `T` (section 4). The stages change one thing at a time.

| Stage | What is new | Training engines | Judge engines |
|---|---|---|---|
| Start | long flights, turbine wear (HPT, HPT+LPT, LPT) | 12 | 6 |
| Drift 1 | medium flights | 8 | 4 |
| Drift 2 | short flights | 7 | 7 |
| Drift 3 | HPC wear (high-pressure compressor) | 6 | 4 |
| Drift 4 | LPC+HPC wear (both compressors) | 6 | 4 |
| Drift 5 | fan wear | 6 | 4 |
| Drift 6 | all parts wearing together | 15 | 10 |
| **Total** | | **60** | **39** |

**Why this order.** Flight types first, from long to short: each new type lies further from
what the model knows. Then failure types, one at a time, once all flight types are known.

**Why one thing at a time.** Most single combinations (failure type × flight type) have only
about 2 training engines, too few to learn from (`docs/data/engine_counts.csv`).

**The stage rule** (used everywhere, `stage_of` in `scripts/build_schedule.py`):
turbine wear → the stage is chosen by flight type (long = start, medium = drift 1,
short = drift 2); any other wear → the stage is chosen by failure type.

## 3. The calendar (`data/schedule.csv`, built by `scripts/build_schedule.py`)

All 99 engines, one row per flight (7,473 flights), each with its day, week, stage and role.

**Roles**

| Role | Engines | Meaning |
|---|---|---|
| `initial_training` | 8 of the 12 start training engines (chosen randomly, seed 42) | train the first model (version 1), before the replay (week 0) |
| `replay_train` | the other 52 training engines | fly in the replay; the system learns from them once they have finished |
| `replay_judge` | all 39 test engines | fly in the replay as future engines of their kind; **never** learned from, never part of any decision |

**Rules**

1. Each engine flies **one flight per day**, always in its **true order**, so every RUL stays correct.
2. The engines of a group start on the **same day** and fly side by side, like a real fleet.
3. Training groups come **one after another**: the next stage starts the day after the previous
   stage's last training flight.
4. A stage's judge engines start only after that stage's training engines have **finished**
   (all their true RUL known) **plus 28 days** for retrain, fair comparison and shadow.

**Timeline (113 weeks)**

| Stage | Training engines fly | Judge engines fly |
|---|---|---|
| Start | weeks 1–13 (4 engines; 8 more used before the replay) | weeks 17–31 |
| Drift 1: medium | weeks 13–27 | weeks 32–44 |
| Drift 2: short | weeks 28–42 | weeks 46–59 |
| Drift 3: HPC | weeks 42–56 | weeks 60–73 |
| Drift 4: LPC+HPC | weeks 56–70 | weeks 74–87 |
| Drift 5: fan | weeks 70–84 | weeks 89–103 |
| Drift 6: all parts | weeks 85–98 | weeks 102–113 |

**Checks built into the script** (it refuses to save a calendar that breaks any of them):
all 7,473 flights of 99 engines exactly once; judge engines never marked for training; each
engine in one stage; flights in true order with no gaps (exactly one day apart); all engines of
a group start on the same day; judge engines start only after their stage's training engines
have finished; the engine table and the failure labels match one to one; a spot check of
engines with independently known labels.

## 4. Failure types, measured from the data (study part 3a)

For each engine, each of the 10 true health values was compared at the first and the last second
of its life (`experiments/07_failure_types.py`, `docs/data/health_changes.csv`).
`T` is used only to sort engines into stages; it is never a model input. A real airline learns the
failure type from the repair shop after removal.

- The line between worn and untouched is perfect: untouched parts change by exactly 0, worn parts
  by at least 0.0029.
- Per file, the data matches the NASA paper.
- **Three engines differ from the paper:** DS02 training engines 2, 5 and 10 wear only the HPT,
  not both turbines. They are labelled from the data (`docs/data/engine_failure_types.csv`).

## 5. Can the changes be seen? (study parts 3b to 3d)

**Five methods compared on whole stages** (`experiments/08_drift_visibility.py`):
new flight types are visible to every method (domain classifier AUC 0.998). New failure types are
visible **only** to the domain classifier (AUC 0.76 to 0.94), not to PSI, Jensen–Shannon,
Wasserstein or KS, because they show only in combinations of sensors. Every method was judged
against its **normal noise** (random halves of known engines); textbook thresholds would have
flagged most columns even when nothing changed.

**Fair comparison (same flight mix):** the classifier's scores barely moved, so it detects the
failure type itself. PSI's "fan is visible" came from the missing short flights, not from fan wear.

**Small and growing piles** (`09_drift_sample_size.py`, `10_drift_accumulated.py`):
flight types are seen with ~10 flights; failure types were hard to see in raw numbers, because a new
kind of wear only shows once the wear has started and is hidden by the flight's ups and downs.

**Residuals** (`11_drift_residuals.py`): a healthy-engine model predicts what each sensor should show
for the current flight conditions; residual = actual − expected. With residuals, HPC and fan wear
are seen reliably after ~80 flights, all-parts wear after ~320 flights.

## 6. The alarm design

- **Method:** a domain classifier ("can a small model tell new flights from known ones?"),
  always tested on engines it never studied. PSI stays as a helper showing which sensors moved.
- **Inputs:** raw per-flight numbers (catch new flight types) plus residuals (catch new failure types).
- **Window:** the last 4 weeks of flights from training engines the current model has not learned yet.
- **Score:** median of 5 comparisons, each on 100 flights.
- **Line:** set once per model version from normal noise (20 runs, the value beaten by only 1 in 20).
- **Alarm:** score above the line **two weeks in a row**.
- **After an alarm:** no more ringing for that change; wait until the engines that caused it have
  finished (their true RUL is known); retrain on all finished training engines; fair comparison and
  shadow (3 weeks); promote.
- **Only training engines** feed the alarm and the retraining. Judge engines only receive predictions
  and are graded.
- **No age matching** (decided against as an unnecessary layer). False alarms are handled another
  way in Phase 7 and must pass Test 5.

## 7. Result of the replay test (`experiments/12_replay_alarm_test.py`)

| Stage | Training engines fly | Alarm | Model that knows it promoted |
|---|---|---|---|
| Quiet start | weeks 1–13 | none | – |
| Drift 1: medium | weeks 13–27 | week 15 | week 30 |
| Drift 2: short | weeks 28–42 | week 31 | week 45 |
| Drift 3: HPC | weeks 42–56 | week 46 | week 59 |
| Drift 4: LPC+HPC | weeks 56–70 | week 60 | week 73 |
| Drift 5: fan | weeks 70–84 | week 74 | week 87 |
| Drift 6: all parts | weeks 85–98 | week 88 | ~week 101 |

**6 alarms, one per drift, none in the quiet start, no repeated alarms.** Each drift was caught within
about 2 weeks of the alarm being able to see it. The line got steadier as the system learned more
engines (0.75 with 8 known engines, about 0.57–0.64 with 20–45).

## 8. Open points (for later phases)

- **The quiet start has the thinnest margin:** one week crossed the line; the two-week rule held it.
  Phase 7 runs a dedicated false-alarm test (Test 5).
- **Re-run with the proper healthy-engine model** (Phase 2) and the real alarm code (Phase 7):
  again 6 alarms, one per drift.
- **Does each stage hurt, and is the model accurate after learning it?** Phase 3, with the real model:
  staged training on training engines, graded on each stage's judge engines. Goal: after learning a
  stage, accuracy on its judge engines is as good as normal training (at most 20% worse than the
  model trained on all 60 training engines).
- **The next drift arrives during the loop:** kept on purpose (realistic). Retrain only on finished
  engines; the alarm is paused during the loop; shadow checks technical sanity, not accuracy, when the
  live traffic is a new kind (Phase 8).
- **This is a simulation:** engines live 60–100 flights instead of thousands, and true RUL is known
  once an engine finishes. Claims are "proven on NASA's realistic simulation, using only information a
  real airline would have", not "proven on a real airline" (`docs/limitations.md`).
