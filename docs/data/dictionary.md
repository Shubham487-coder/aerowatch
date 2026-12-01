# Data dictionary

The "legend" for the N-CMAPSS data, like the reference ranges printed on a blood test.
For every measurement it gives: what it is in plain words, where it sits in the engine,
its unit, and its lowest and highest value in our data.

- **Source of the meanings and units:** Arias Chao et al., *Data* 2021 (the N-CMAPSS paper).
- **Source of the numbers:** `experiments/05_data_dictionary.py`, saved in `docs/data/ranges.csv`.
  Run that script again to reproduce them.

## How the engine is built (to read the tables below)

Air flows through the engine from front to back, like water through a series of rooms:

1. **Fan**: the big blades at the front. Most of the air it pushes goes *around* the core,
   through the **bypass duct**, and gives most of the thrust.
2. **Low-pressure compressor (LPC)**: the first "squeezer"; it squeezes the air a little.
3. **High-pressure compressor (HPC)**: the second squeezer; it squeezes the air a lot.
4. **Burner**: fuel is added and burned. This is the hottest place.
5. **High-pressure turbine (HPT)**: the hot gas spins it; it drives the HPC.
6. **Low-pressure turbine (LPT)**: spins next; it drives the fan and the LPC.
7. The gas leaves at the back.

Two shafts connect the parts: the **fan shaft** (fan + LPC + LPT, speed `Nf`)
and the **core shaft** (HPC + HPT, speed `Nc`).

## Units used

| Unit | Meaning | To convert |
|---|---|---|
| ft | feet | × 0.3048 = metres |
| °R | degrees Rankine, NASA's temperature scale | (°R − 491.67) × 5/9 = °C |
| psia | pounds per square inch (absolute pressure) | × 0.0689 = bar; normal air at sea level is 14.7 psia ≈ 1 bar |
| rpm | turns per minute | |
| pps | pounds per second | × 0.4536 = kg per second |
| % | percent | |

## 1. Flight conditions (`W`): the situation the engine is in

These are inputs to the model, and the basis for drift detection.

| Name | In plain words | Unit | Lowest | Highest | In everyday units |
|---|---|---|---|---|---|
| `alt` | altitude: how high the plane flies | ft | 3,001 | 35,033 | about 900 m to 10,700 m |
| `Mach` | speed, as a fraction of the speed of sound | – | 0.0003 | 0.749 | up to 75% of the speed of sound |
| `TRA` | throttle position set by the pilot | % | 23.6 | 88.8 | |
| `T2` | temperature of the air entering the engine | °R | 421.4 | 534.4 | about −39 °C to +24 °C |

## 2. Engine sensors (`X_s`): what the engine measures inside itself

These are inputs to the model. Wear shows up here: as the engine ages, it runs hotter
and burns more fuel for the same work.

| Name | In plain words | Where | Unit | Lowest | Highest | In everyday units |
|---|---|---|---|---|---|---|
| `T24` | air temperature after the first squeezer | LPC exit | °R | 483.4 | 637.1 | about −5 °C to 81 °C |
| `T30` | air temperature after the second squeezer | HPC exit | °R | 1,061.0 | 1,548.0 | about 316 °C to 587 °C |
| `T48` | hot gas temperature after the first turbine | HPT exit | °R | 916.7 | 2,006.1 | about 236 °C to 841 °C |
| `T50` | gas temperature after the last turbine (exhaust) | LPT exit | °R | 677.0 | 1,374.8 | about 103 °C to 491 °C |
| `P15` | air pressure in the bypass duct | bypass | psia | 5.82 | 20.45 | |
| `P2` | air pressure entering the engine | fan inlet | psia | 4.37 | 15.70 | about 0.3 to 1.08 bar |
| `P21` | air pressure after the fan | fan exit | psia | 5.91 | 20.76 | |
| `P24` | air pressure after the first squeezer | LPC exit | psia | 6.82 | 26.45 | |
| `Ps30` | air pressure after the second squeezer (static) | HPC exit | psia | 77.76 | 457.37 | about 5.4 to 31.5 bar |
| `P40` | gas pressure after the burner | burner exit | psia | 79.48 | 463.83 | about 5.5 to 32 bar |
| `P50` | gas pressure after the last turbine | LPT exit | psia | 4.10 | 16.88 | |
| `Nf` | how fast the fan shaft turns | fan shaft | rpm | 1,467.5 | 2,293.2 | |
| `Nc` | how fast the core shaft turns | core shaft | rpm | 7,341.5 | 8,921.4 | |
| `Wf` | how much fuel is burned | burner | pps | 0.287 | 5.817 | about 0.13 to 2.6 kg/s |

## 3. What we predict (`Y`)

| Name | In plain words | Unit | Lowest | Highest |
|---|---|---|---|---|
| `RUL` | remaining useful life: how many more flights until the engine fails | flights | 0 | 99 |

## 4. Labels (`A`): information about each row, not measurements

No ranges, because these are labels, not measurements.

| Name | In plain words | Values |
|---|---|---|
| `unit` | engine number (within a file) | whole numbers |
| `cycle` | flight number in that engine's life | 1, 2, 3, ... |
| `Fc` | flight type | 1 = short, 2 = medium, 3 = long flights |
| `hs` | health state | **1 = healthy, 0 = fault has started** |

## 5. In the files but never used

| Drawer | What it is | Why we don't use it |
|---|---|---|
| `X_v` | 14 "virtual" sensors computed inside the simulator | they don't exist on a real aircraft |
| `T` | 10 true hidden health values of the engine parts | a real airline never knows them; used only offline to check our drift detector |

## How the ranges were made, and why

- **Lowest and highest of the complete data**: all 9 usable files, all flight types,
  and both NASA groups (training engines and test engines). The data guard in Phase 5
  uses these as **hard limits** ("is this value even possible?").
- **Why the complete data, including the test engines?** The guard is not the model.
  It learns nothing and predicts nothing; it only decides "possible or broken". In a real
  company these limits would come from the engine maker's manual, known in advance.
  The complete data is our stand-in for that manual, and it guarantees the guard never
  blocks real data.
- **Why no extra safety margin?** The ranges already cover every real value in our project,
  so a margin would only make the fence looser. With wide ranges (T48 is about 1,090 °R wide),
  a 10% margin would let a sensor that is off by about 110 °R pass unnoticed.
- **Hard limits are only layer 1.** Because each range must cover a whole flight (climb,
  cruise, descent), it is naturally wide. Phase 5 adds a stuck-sensor check, a sudden-jump check
  and a "mostly" setting; later, the healthy-engine model adds a check of each value against
  what is expected for the current flight conditions.

## Things to know about the data

- **Recording starts at about 3,000 ft.** Take-off and landing close to the ground are not in the data.
- **Mach close to 0 at 3,000 ft** (lowest value 0.0003) is physically impossible; a plane cannot
  hover. It is a quirk of the simulator. It does not affect the guard, but do not build any rule on it.
- **RUL never goes above 99.** No engine lives more than 100 flights, because NASA sped up the ageing.
  Real engines fly thousands of flights; the method carries over, the absolute numbers do not.
- **The data is complete and clean.** The script checked every file: all drawers present,
  the right number of columns, the same 19 names in every file, and not a single empty value.
