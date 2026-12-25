"""Unit test for the flight-table builder, on a tiny fake fleet."""

import numpy as np
import pandas as pd

from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import CONDITIONS, SENSORS, HealthyEngineModel


def _fleet() -> pd.DataFrame:
    """2 engines x 6 flights x 20 moments. Flights 1-3 healthy, 4-6 worn (+5 on every sensor)."""
    rng = np.random.default_rng(0)
    rows = []
    for unit in (1, 2):
        for cycle in range(1, 7):
            moments = pd.DataFrame(rng.normal(size=(20, len(CONDITIONS))), columns=CONDITIONS)
            worn = cycle >= 4
            for i, sensor in enumerate(SENSORS):
                moments[sensor] = 100 + i + 3 * moments["alt"] + moments["TRA"] ** 2 + 5.0 * worn
            moments["file"], moments["unit"], moments["cycle"] = "DS99", unit, cycle
            moments["t"] = np.arange(20) * 10
            moments["flight_class"], moments["health_state"] = 3, int(not worn)
            moments["rul"] = 6 - cycle
            rows.append(moments)
    return pd.concat(rows, ignore_index=True)


def test_builds_one_labelled_row_per_flight_with_visible_wear() -> None:
    fleet = _fleet()
    table = build_flight_table(fleet, HealthyEngineModel().fit(fleet))
    assert table.shape == (12, 164)
    healthy, worn = table[table["health_state"] == 1], table[table["health_state"] == 0]
    assert healthy["T50_mean"].abs().max() < 0.1
    assert (worn["T50_mean"] > 4.9).all()
    assert table.loc[table["unit"] == 1, "rul_label"].tolist() == [2, 2, 2, 2, 1, 0]


def test_without_label_for_engines_still_flying() -> None:
    fleet = _fleet()
    model = HealthyEngineModel().fit(fleet)
    flying = fleet[fleet["cycle"] <= 3]  # only healthy flights so far: not finished
    table = build_flight_table(flying, model, with_label=False)
    assert "rul_label" not in table.columns
    assert table.shape == (6, 163)
