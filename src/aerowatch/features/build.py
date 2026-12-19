"""Flight-table builder: the one way to turn flight moments into model-ready flight rows.

moments → residuals (healthy-engine model of the current version) → one row per flight
→ wear trends → piece-wise RUL label (only for engines that have finished).
The healthy-engine model must already be taught on the current version's known engines.
For trends, pass each engine's earlier flights too, then keep the rows you need.
"""

import pandas as pd

from aerowatch.features.aggregate import summarise_flights
from aerowatch.features.condition_norm import HealthyEngineModel
from aerowatch.features.labels import add_rul_label
from aerowatch.features.trends import add_trends


def build_flight_table(
    seconds: pd.DataFrame, healthy_model: HealthyEngineModel, with_label: bool = True
) -> pd.DataFrame:
    """One row per flight: identity, flight class, length, 72 summary numbers, 28 trends,
    raw rul and health_state, and (with_label=True) the piece-wise rul_label."""
    flights = add_trends(summarise_flights(healthy_model.residuals(seconds)))
    return add_rul_label(flights) if with_label else flights
