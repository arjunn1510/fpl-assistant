import pandas as pd

from fpl.inference.predict import availability, future_features, per_gameweek

WINDOWS = [3, 5]


def test_availability() -> None:
    players = pd.DataFrame(
        {
            "status": ["a", "d", "i", "u", "i"],
            "chance_of_playing_next_round": [None, 75, 0, None, None],
        }
    )
    # no news -> 1; doubtful -> 75%; injured 0% -> 0; left the club / injured with no % -> 0
    assert availability(players).tolist() == [1.0, 0.75, 0.0, 0.0, 0.0]


def rows() -> pd.DataFrame:
    """One player: 2 played fixtures (GW1-2), then 3 upcoming fixtures, with a double in GW4."""
    return pd.DataFrame(
        {
            "season": "live",
            "element": 1,
            "fixture": range(5),
            "GW": [1, 2, 3, 4, 4],
            "kickoff_time": pd.to_datetime(["2099-08-01", "2099-08-08", "2099-08-15", "2099-08-22", "2099-08-25"]),
            "future": [False, False, True, True, True],
            "total_points": [2, 8, None, None, None],
            "minutes": [90, 90, None, None, None],
            "expected_goals": [0.1, 0.5, None, None, None],
            "expected_assists": [0.0, 0.2, None, None, None],
            "starts": [1, 1, None, None, None],
            "was_home": [True, False, True, False, True],
            "value": [55] * 5,
            "position": "MID",
            "difficulty": [2, 3, 4, 2, 5],
        }
    )


def test_future_fixtures_all_get_todays_form() -> None:
    future = future_features(rows(), WINDOWS)
    assert len(future) == 3
    # Form = average of the 2 played games, for every upcoming fixture (not diluted by empty future rows).
    assert future["points_avg3"].tolist() == [5.0, 5.0, 5.0]
    assert future["games_before"].tolist() == [2, 2, 2]
    # Fixture details still change per fixture.
    assert future["difficulty"].tolist() == [4, 2, 5]


def test_per_gameweek_sums_doubles_zeros_blanks_and_scales_by_availability() -> None:
    future = pd.DataFrame(
        {
            "element": [1, 1, 1],
            "GW": [3, 4, 4],
            "fixture": [10, 11, 12],
            "was_home": [1, 1, 0],
            "pred": [2.0, 3.0, 4.0],
            "minutes_avg3": [80.0] * 3,
            "games_before": [5] * 3,
        }
    )
    players = pd.DataFrame(
        {
            "id": [1, 2],
            "web_name": ["A", "B"],
            "team": [1, 2],
            "element_type": [3, 1],
            "now_cost": [55, 40],
            "status": ["d", "a"],
            "news": ["", ""],
            "availability": [0.5, 1.0],
        }
    )
    out = per_gameweek(future, players, gws=[3, 4, 5], limited_games=3).set_index(["element", "GW"])
    assert out.loc[(1, 3), "pred_points"] == 1.0  # 2.0 x 50% chance of playing
    assert out.loc[(1, 4), "n_fixtures"] == 2  # double gameweek
    assert out.loc[(1, 4), "pred_points"] == 3.5  # (3 + 4) x 50%
    assert out.loc[(1, 4), "n_home"] == 1
    assert out.loc[(1, 5), "pred_points"] == 0  # blank gameweek
    assert out.loc[(1, 3), "exp_minutes"] == 40  # 80 x 50%
    assert out.loc[(2, 3), "pred_points"] == 0  # player with no fixtures at all
    assert out.loc[(2, 3), "limited_data"]
    assert not out.loc[(1, 3), "limited_data"]
    assert out.loc[(1, 3), "price"] == 5.5
