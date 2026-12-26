"""Before any long run: does every engine get the same features alone as within the whole fleet?

The API computes one engine at a time; experiments and training compute the whole fleet at once.
For every model version (its own healthy-engine model) and every one of the 99 engines, this
compares the engine's feature table computed alone with its rows in the whole-fleet table, bit
for bit. If all are identical, the API's answers can only differ from experiment 35 by its
1-decimal rounding. About 15-20 minutes.
Run: uv run python scripts/check_batch_independence.py
"""

import time

import numpy as np
import pandas as pd

from aerowatch.data.versions import versions_from
from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import HealthyEngineModel
from aerowatch.models.rul import NOT_INPUTS

KEYS = ["file", "unit", "cycle"]


def main() -> None:
    print(f"pandas {pd.__version__}, numpy {np.__version__}")
    moments = pd.read_parquet("data/processed/moments.parquet")
    known = versions_from(pd.read_csv("data/schedule.csv"))
    engines = moments.groupby("engine")
    start, problems = time.perf_counter(), 0

    for version, its_engines in known.items():
        healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(its_engines)])
        fleet = build_flight_table(moments, healthy, with_label=False)
        features = [c for c in fleet.columns if c not in NOT_INPUTS and c not in KEYS]
        fleet_values = fleet.set_index(KEYS)[features]
        differing: dict[str, int] = {}
        for _, seconds in engines:
            alone = build_flight_table(seconds, healthy, with_label=False).set_index(KEYS)
            a = alone[features].to_numpy("float64")
            b = fleet_values.loc[alone.index].to_numpy("float64")
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            for column in np.array(features)[~same.all(axis=0)]:
                differing[column] = differing.get(column, 0) + 1
        problems += len(differing)
        minutes = (time.perf_counter() - start) / 60
        verdict = "all identical" if not differing else f"{len(differing)} columns DIFFER"
        count = moments["engine"].nunique()
        print(f"v{version}: {count} engines alone vs fleet: {verdict} ({minutes:.1f} min)")
        if differing:
            worst = sorted(differing.items(), key=lambda kv: -kv[1])[:8]
            print(f"   e.g. (column: engines affected) {worst}")

    print("\nsafe to run the long chain" if not problems else "\nNOT SAFE: fix this first")


if __name__ == "__main__":
    main()
