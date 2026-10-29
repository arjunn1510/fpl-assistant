"""Step 4: simple rules the real model must beat.

Run from backend/:  uv run python -m fpl.training.baselines
"""

import pandas as pd
import yaml

from fpl.data.fetch import CONFIG
from fpl.features.build import TARGET, build_features, load_history
from fpl.training.evaluate import mae_breakdown
from fpl.training.split import folds


def baselines(train: pd.DataFrame, valid: pd.DataFrame) -> dict[str, pd.Series]:
    """Each baseline only learns from `train` (a single number), then predicts every `valid` row."""
    mean, median = train[TARGET].mean(), train[TARGET].median()
    return {
        "global mean": pd.Series(mean, index=valid.index),
        "global median": pd.Series(median, index=valid.index),
        # No history yet (first fixture of the season) -> fall back to the global mean.
        "last-5 average": valid["points_avg5"].fillna(mean),
    }


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    df = build_features(load_history(config["history_seasons"]), config["rolling_windows"])

    for valid_season, train, valid in folds(df, config["split"]):
        print(f"\n=== train {sorted(train['season'].unique())} -> validate {valid_season} "
              f"({len(train)} / {len(valid)} rows) ===")
        table = pd.DataFrame({name: mae_breakdown(valid, pred, TARGET) for name, pred in baselines(train, valid).items()})
        print(table.to_string())


if __name__ == "__main__":
    main()
