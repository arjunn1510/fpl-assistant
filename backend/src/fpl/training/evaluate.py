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


def starter_rank_corr(rows: pd.DataFrame, pred: pd.Series, target: str) -> float:
    """Does the model put starters (60+ minutes) in the right ORDER? Spearman rank correlation per gameweek, averaged.

    1 = perfect order, 0 = random, -1 = backwards. Picking an XI or a captain is a ranking job within one gameweek,
    so this matters as much as MAE.
    """
    starters = rows[rows["minutes"] >= 60]
    df = starters[["season", "GW", target]].assign(pred=pred[starters.index])
    # A gameweek where the model predicts one constant value gives NaN (no order at all); mean() skips it.
    per_gw = [g[target].corr(g["pred"], method="spearman") for _, g in df.groupby(["season", "GW"])]
    return round(float(pd.Series(per_gw).mean()), 3)
