import pandas as pd
import pytest

from fpl.training.evaluate import mae_breakdown, starter_rank_corr
from fpl.training.runlog import log_run
from fpl.training.split import folds
from fpl.training.train import make_lgbm, make_ridge

DF = pd.DataFrame({"season": ["2022-23", "2023-24", "2024-25"], "x": [1, 2, 3]})


def test_folds_train_only_on_older_seasons() -> None:
    split = {"folds": [{"train": ["2022-23", "2023-24"], "valid": "2024-25"}]}
    ((season, train, valid),) = folds(DF, split)
    assert season == "2024-25"
    assert set(train["season"]) == {"2022-23", "2023-24"}
    assert set(valid["season"]) == {"2024-25"}


def test_folds_reject_training_on_the_future() -> None:
    split = {"folds": [{"train": ["2024-25"], "valid": "2023-24"}]}
    with pytest.raises(ValueError, match="older/same season"):
        list(folds(DF, split))


def test_models_train_on_gaps_and_positions() -> None:
    """Real data has missing history (NaN) and a text-like position column; both models must cope."""
    n = 60
    X = pd.DataFrame(
        {
            "points_avg3": [float("nan"), *range(n - 1)],
            "price": [5.0] * n,
            "position": pd.Categorical(["GK", "DEF", "MID", "FWD"] * (n // 4)),
        }
    )
    y = pd.Series(range(n), dtype=float)
    for model in [
        make_ridge(list(X.columns), alpha=1.0),
        make_lgbm({"n_estimators": 5, "min_child_samples": 5}, seed=0),
    ]:
        model.fit(X, y)
        assert len(model.predict(X)) == n


def test_mae_breakdown() -> None:
    rows = pd.DataFrame({"total_points": [2, 10, 0], "position": ["MID", "FWD", "MID"], "minutes": [90, 90, 0]})
    out = mae_breakdown(rows, pd.Series([1, 6, 0]), "total_points")
    assert out["overall"] == pytest.approx((1 + 4 + 0) / 3, abs=1e-3)
    assert out["MID"] == 0.5
    assert out["FWD"] == 4
    assert out["0 (didn't play)"] == 0


def test_starter_rank_corr_only_counts_starters_per_gameweek() -> None:
    rows = pd.DataFrame(
        {
            "season": ["2024-25"] * 6,
            "GW": [1, 1, 1, 2, 2, 2],
            "minutes": [90, 90, 0, 90, 90, 90],
            "total_points": [2, 8, 15, 1, 5, 9],
        }
    )
    # GW1: starters in perfect order (the 0-minute row is ignored). GW2: exactly backwards.
    pred = pd.Series([1.0, 3.0, 0.0, 9.0, 5.0, 1.0])
    assert starter_rank_corr(rows, pred, "total_points") == 0.0  # mean of +1 and -1
    assert starter_rank_corr(rows.iloc[:3], pred.iloc[:3], "total_points") == 1.0


def test_log_run_appends_without_repeating_the_header(tmp_path) -> None:
    path = tmp_path / "artifacts" / "runs.csv"
    log_run(pd.DataFrame({"model": ["a"], "mae": [1.0]}), path)
    log_run(pd.DataFrame({"model": ["b"], "mae": [2.0]}), path)
    assert list(pd.read_csv(path)["model"]) == ["a", "b"]
