import pandas as pd

from fpl.features.build import build_features, history_columns

WINDOWS = [3, 5]


def one_player() -> pd.DataFrame:
    """One player, GW1-4, with a double gameweek in GW3 (two fixtures)."""
    gws = [1, 2, 3, 3, 4]
    return pd.DataFrame(
        {
            "season": "2099-00",
            "element": 1,
            "GW": gws,
            "kickoff_time": pd.to_datetime(["2099-08-01", "2099-08-08", "2099-08-15", "2099-08-18", "2099-08-22"]),
            "total_points": [2, 6, 1, 9, 3],
            "minutes": [90, 90, 60, 90, 45],
            "expected_goals": [0.1, 0.5, 0.0, 0.8, 0.2],
            "expected_assists": [0.0, 0.2, 0.1, 0.3, 0.0],
            "starts": [1, 1, 1, 1, 0],
            "was_home": [True, False, True, False, True],
            "value": [55] * len(gws),
            "position": "MID",
            "difficulty": [2, 3, 4, 2, 3],
        }
    )


def features(df: pd.DataFrame) -> pd.DataFrame:
    return build_features(df, WINDOWS)[history_columns(WINDOWS)]


def test_gameweek_features_never_use_that_gameweeks_results() -> None:
    raw = one_player()
    changed = raw.copy()
    in_gw3 = changed["GW"] == 3
    for col in ["total_points", "minutes", "expected_goals", "expected_assists", "starts"]:
        changed.loc[in_gw3, col] = 999

    before, after = features(raw), features(changed)
    up_to_gw3 = (raw["GW"] <= 3).to_numpy()
    pd.testing.assert_frame_equal(before[up_to_gw3], after[up_to_gw3])
    # Sanity check that features do use the past: GW4 must see the change.
    assert not before[raw["GW"] == 4].equals(after[raw["GW"] == 4])


def test_double_gameweek_second_fixture_does_not_see_first() -> None:
    feats = features(one_player())
    first, second = feats[one_player()["GW"] == 3].to_numpy()
    assert (pd.isna(first) & pd.isna(second) | (first == second)).all()


def test_double_gameweek_as_first_ever_gameweek_stays_empty() -> None:
    raw = one_player()
    raw["GW"] = [1, 1, 2, 3, 4]  # the player's very first gameweek is a double
    feats = features(raw)
    assert feats.iloc[1].drop("games_before").isna().all()  # must not borrow fixture 1's result


def test_first_fixture_has_no_history() -> None:
    feats = build_features(one_player(), WINDOWS)
    assert feats.loc[0, "points_avg3"] != feats.loc[0, "points_avg3"]  # NaN
    assert feats.loc[0, "games_before"] == 0
    assert feats.loc[1, "points_avg3"] == 2  # GW2 sees only GW1
