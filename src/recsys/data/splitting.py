"""Per-user chronological leave-one-out split."""

import pandas as pd


def leave_one_out_split(
    interactions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Return (train, validation, test, number_of_excluded_users).

    Each user's latest event is the test item and the one before it the
    validation item. Timestamp ties are broken by item ID, so no random seed
    is needed. Users with fewer than 3 events are excluded.
    """
    ordered = interactions.sort_values(["user_id", "timestamp", "item_id"], kind="stable")
    sizes = ordered.groupby("user_id")["item_id"].transform("size")
    excluded = int(ordered.loc[sizes < 3, "user_id"].nunique())
    ordered = ordered[sizes >= 3]
    from_end = ordered.groupby("user_id").cumcount(ascending=False)
    return (
        ordered[from_end >= 2].reset_index(drop=True),
        ordered[from_end == 1].reset_index(drop=True),
        ordered[from_end == 0].reset_index(drop=True),
        excluded,
    )
