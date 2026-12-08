"""Append one row per (model, fold) to artifacts/runs.csv."""

from pathlib import Path

import pandas as pd

from fpl.data.fetch import BACKEND

RUNS = BACKEND / "artifacts" / "runs.csv"


def log_run(rows: pd.DataFrame, path: Path = RUNS) -> None:
    """Append rows; write the header only when the file is new.

    Assumes the columns never change; move the old runs.csv aside if they do.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)
