import pandas as pd
import pytest

from fpl.training.evaluate import mae_breakdown
from fpl.training.split import folds

DF = pd.DataFrame({"season": ["2022-23", "2023-24", "2024-25"], "x": [1, 2, 3]})


def test_folds_train_only_on_older_seasons() -> None:
    split = {"folds": [{"train": ["2022-23", "2023-24"], "valid": "2024-25"}]}
    (season, train, valid), = folds(DF, split)
    assert season == "2024-25"
    assert set(train["season"]) == {"2022-23", "2023-24"}
    assert set(valid["season"]) == {"2024-25"}


def test_folds_reject_training_on_the_future() -> None:
    split = {"folds": [{"train": ["2024-25"], "valid": "2023-24"}]}
    with pytest.raises(ValueError, match="older/same season"):
        list(folds(DF, split))


def test_mae_breakdown() -> None:
    rows = pd.DataFrame({"total_points": [2, 10, 0], "position": ["MID", "FWD", "MID"], "minutes": [90, 90, 0]})
    out = mae_breakdown(rows, pd.Series([1, 6, 0]), "total_points")
    assert out["overall"] == pytest.approx((1 + 4 + 0) / 3, abs=1e-3)
    assert out["MID"] == 0.5
    assert out["FWD"] == 4
    assert out["0 (didn't play)"] == 0
