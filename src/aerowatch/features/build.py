"""Flight-table builder: the one way to turn flight moments into model-ready flight rows.

moments → residuals (healthy-engine model of the current version) → one row per flight
→ wear trends → flight-phase means → own baseline → piece-wise RUL label (only for engines that
have finished). This is the final model's flight table (decision 005).
The healthy-engine model must already be taught on the current version's known engines.
For trends and the own baseline, pass each engine's earlier flights too, then keep the rows
you need.
"""

import pandas as pd

from aerowatch.features.aggregate import summarise_flights
from aerowatch.features.condition_norm import HealthyEngineModel
from aerowatch.features.labels import add_rul_label
from aerowatch.features.own_baseline import add_own_baseline
from aerowatch.features.phases import add_phase_means
from aerowatch.features.trends import add_trends


def build_flight_table(
    seconds: pd.DataFrame, healthy_model: HealthyEngineModel, with_label: bool = True
) -> pd.DataFrame:
    """One row per flight: identity, flight class, length, 72 summary numbers, 28 trends,
    42 phase means, 14 own-baseline numbers, raw rul and health_state, and (with_label=True)
    the piece-wise rul_label."""
    residuals = healthy_model.residuals(seconds)
    flights = add_trends(summarise_flights(residuals))
    flights = add_own_baseline(add_phase_means(flights, residuals))
    return add_rul_label(flights) if with_label else flights
