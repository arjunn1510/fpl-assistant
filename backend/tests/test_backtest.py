import pandas as pd

from fpl.advisor.backtest import gw_points, window_rows
from fpl.features.build import build_features

# Ids: 1-2 GK, 3-7 DEF, 8-12 MID, 13-15 FWD. XI = 1, 3-6, 8-11, 13-14 (4-4-2). Bench: GK 2, then 7, 12, 15.
POS = (
    {1: "GK", 2: "GK"}
    | {i: "DEF" for i in range(3, 8)}
    | {i: "MID" for i in range(8, 13)}
    | {i: "FWD" for i in range(13, 16)}
)
ROLES = {2: "bench GK", 7: "bench 1", 12: "bench 2", 15: "bench 3"}


def lineup(captain: int = 13, vice: int = 8) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "position": POS,
            "role": {i: ROLES.get(i, "XI") for i in POS},
            "captain": {i: i == captain for i in POS},
            "vice_captain": {i: i == vice for i in POS},
        }
    )


def actual(points: dict[int, int] | None = None, minutes: dict[int, int] | None = None) -> pd.DataFrame:
    """Everyone plays 90 and scores 2, unless overridden. A player with 0 minutes scores 0."""
    df = pd.DataFrame(
        {"total_points": {i: 2 for i in POS} | (points or {}), "minutes": {i: 90 for i in POS} | (minutes or {})}
    )
    return df.assign(total_points=df["total_points"].where(df["minutes"] > 0, 0))


def test_everyone_plays_captain_doubled() -> None:
    assert gw_points(lineup(), actual({13: 10})) == 10 * 2 + 2 * 10  # captain 10 x2 + 10 others x 2


def test_bench_order_and_gk_only_for_gk() -> None:
    # GK 1 and MID 8 don't play: bench GK replaces the GK, bench 1 (DEF 7, 5 pts) replaces the MID.
    pts = gw_points(lineup(), actual({2: 3, 7: 5, 12: 9}, {1: 0, 8: 0}))
    assert pts == 2 * 9 + 2 + 3 + 5  # 9 regular starters (incl. captain doubled = +2), bench GK 3, DEF 5


def test_sub_skipped_if_formation_breaks() -> None:
    # DEF 3, 4, 5 (of 4 starting DEF) don't play. DEF 7 replaces 3 (4 DEF left), MID 12 replaces 4 (3 DEF left),
    # but FWD 15 may not replace 5: that would leave 2 DEF. So 5 stays in with 0 points.
    pts = gw_points(lineup(), actual(minutes={3: 0, 4: 0, 5: 0}))
    assert pts == 2 * 8 + 2 + 2 * 2  # 8 starters who played, captain bonus, subs 7 and 12


def test_vice_doubled_when_captain_does_not_play() -> None:
    pts = gw_points(lineup(captain=13, vice=8), actual({8: 6}, {13: 0}))
    # Captain FWD 13 out: bench 1 (DEF 7) comes on, 1 FWD left is still legal. Vice 8 is doubled instead.
    assert pts == 6 * 2 + 2 * 9 + 2  # vice x2, 9 other starters, DEF 7 sub


def test_window_freezes_form_at_first_fixture() -> None:
    df = pd.DataFrame(
        {
            "season": "2099-00",
            "element": 1,
            "GW": [1, 2, 3, 4],
            "kickoff_time": pd.to_datetime(["2099-08-01", "2099-08-08", "2099-08-15", "2099-08-22"]),
            "total_points": [2, 10, 10, 10],
            "minutes": 90,
            "expected_goals": 0.0,
            "expected_assists": 0.0,
            "starts": 1,
            "was_home": True,
            "value": [50, 50, 55, 60],
            "position": "MID",
            "difficulty": [2, 3, 4, 5],
        }
    )
    rows = window_rows(build_features(df, [3, 5]), gw=2, windows=[3, 5])
    assert rows["GW"].tolist() == [2, 3, 4]
    assert rows["points_avg3"].tolist() == [2.0, 2.0, 2.0]  # only GW1 known when deciding before GW2
    assert rows["price"].tolist() == [5.0, 5.0, 5.0]  # future price rises unknown
    assert rows["difficulty"].tolist() == [3, 4, 5]  # fixture details still change
