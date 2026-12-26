"""How do one engine's flight summaries differ alone vs. within the whole fleet? (about 2 minutes)

Uses the same residuals for both (so only the summary step is compared) and prints, per summary
column that differs, how many flights differ and by how much (absolute and relative).
Run: uv run python scripts/probe_summaries.py
"""

import numpy as np
import pandas as pd

from aerowatch.data.versions import versions_from
from aerowatch.features.aggregate import summarise_flights
from aerowatch.features.condition_norm import CONDITIONS, SENSORS, HealthyEngineModel

ENGINE, CYCLE, VERSION = "DS06/4", 4, 3  # one of the differing flights from the diagnostic
KEYS = ["file", "unit", "cycle"]


def main() -> None:
    print(f"pandas {pd.__version__}, numpy {np.__version__}")
    moments = pd.read_parquet("data/processed/moments.parquet")
    print("column types:", moments[["file", "unit", "cycle", "t", "alt", "T24"]].dtypes.to_dict())
    known = versions_from(pd.read_csv("data/schedule.csv"))[VERSION]
    healthy = HealthyEngineModel().fit(moments[moments["engine"].isin(known)])

    residuals = healthy.residuals(moments)
    mine = residuals[(residuals["engine"] == ENGINE) & (residuals["cycle"] <= CYCLE)]
    alone = summarise_flights(mine.copy())
    fleet = summarise_flights(residuals)
    fleet = alone[KEYS].merge(fleet, on=KEYS, how="left")
    same_keys = alone[KEYS].equals(fleet[KEYS])
    print(f"{ENGINE}: {len(alone)} flights; same flight keys in both: {same_keys}")

    stats = [c for c in alone.columns if c.split("_")[0] in CONDITIONS + SENSORS]
    rows = []
    for c in stats:
        a, f = alone[c].to_numpy("float64"), fleet[c].to_numpy("float64")
        if not np.array_equal(a, f):
            gap = np.abs(a - f)
            relative = (gap / np.abs(f).clip(1e-12)).max()
            rows.append(
                {
                    "column": c,
                    "flights_differing": int((gap > 0).sum()),
                    "largest_gap": gap.max(),
                    "relative": relative,
                }
            )
    table = pd.DataFrame(rows)
    print(f"\n{len(table)} of {len(stats)} summary columns differ")
    if len(table):
        table["kind"] = table["column"].str.rsplit("_", n=1).str[-1]
        print(table.groupby("kind")["column"].count().to_string())
        print(table.sort_values("relative", ascending=False).head(12).to_string(index=False))


if __name__ == "__main__":
    main()
