import pandas as pd
import pytest

from fpl.data.fetch import REQUIRED, validate


def test_validate_accepts_all_required_columns() -> None:
    df = pd.DataFrame(columns=sorted(REQUIRED["merged_gw.csv"]) + ["some_extra_column"])
    validate(df, "merged_gw.csv", "2099-00")


def test_validate_names_the_missing_column() -> None:
    df = pd.DataFrame(columns=sorted(REQUIRED["merged_gw.csv"] - {"expected_goals"}))
    with pytest.raises(ValueError, match="expected_goals"):
        validate(df, "merged_gw.csv", "2099-00")
