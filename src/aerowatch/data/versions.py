"""Which model version is live in which week, and which training engines each version knows.

From the Phase 1 replay calendar: version 1 learns from the initial training engines; each later
version adds the training engines of the next stage, once all of them have finished. Used by the
week-by-week replays (experiments 31, 34, 35 and the API's real-time test) and, later, Phase 8.
"""

import pandas as pd

PROMOTION_WEEK = {1: 0, 2: 30, 3: 45, 4: 59, 5: 73, 6: 87, 7: 101}


def versions_from(schedule: pd.DataFrame) -> dict[int, set[str]]:
    """Version number -> the training engines it learns from. Checks they have all finished."""
    engines = schedule.groupby("engine").agg(
        split=("split", "first"),
        stage=("stage", "first"),
        role=("role", "first"),
        first_week=("week", "min"),
        last_week=("week", "max"),
    )
    train = engines[engines["split"] == "dev"]
    order = train.groupby("stage")["first_week"].min().sort_values().index.tolist()
    versions = {1: set(train.index[train["role"] == "initial_training"])}
    for version in range(2, len(order) + 1):
        versions[version] = set(train.index[train["stage"].isin(order[:version])])
    for version, known in versions.items():
        if version > 1 and (train.loc[sorted(known), "last_week"] >= PROMOTION_WEEK[version]).any():
            raise ValueError(f"v{version}: an engine has not finished by its promotion week")
    return versions


def version_at(week: int) -> int:
    """The version live in a week: the newest one promoted by then."""
    return max(v for v, promoted in PROMOTION_WEEK.items() if promoted <= week)
