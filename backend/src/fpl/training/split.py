"""Time-based split: always train on older seasons and validate on a newer one.

A random split would let the model train on GW20 and be tested on GW19: it would "know the future".
"""

from collections.abc import Iterator

import pandas as pd


def folds(df: pd.DataFrame, split: dict) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Yield (valid_season, train_rows, valid_rows) for each backtest fold in the config."""
    for fold in split["folds"]:
        train_seasons, valid_season = fold["train"], fold["valid"]
        if max(train_seasons) >= valid_season:
            raise ValueError(f"fold trains on {train_seasons} but validates on older/same season {valid_season}")
        yield valid_season, df[df["season"].isin(train_seasons)], df[df["season"] == valid_season]
