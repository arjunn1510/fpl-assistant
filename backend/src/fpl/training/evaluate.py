"""MAE (mean absolute error): the average number of points a prediction is off by. Lower is better."""

import pandas as pd


def minutes_band(minutes: pd.Series) -> pd.Series:
    """Bucket by minutes actually played, to see who the model is good or bad at."""
    return pd.cut(minutes, bins=[-1, 0, 59, 200], labels=["0 (didn't play)", "1-59", "60+"])


def mae_breakdown(rows: pd.DataFrame, pred: pd.Series, target: str) -> pd.Series:
    """Overall MAE, then MAE per position and per minutes band."""
    err = (rows[target] - pred).abs()
    out = {"overall": err.mean()}
    out |= err.groupby(rows["position"], observed=True).mean().to_dict()
    out |= err.groupby(minutes_band(rows["minutes"]), observed=True).mean().to_dict()
    return pd.Series(out).round(3)
