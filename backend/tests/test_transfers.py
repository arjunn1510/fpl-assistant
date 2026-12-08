import pandas as pd

from fpl.advisor.transfers import best_squad, choose, estimate_free_transfers, explain

GWS = [10, 11]


def universe() -> tuple[pd.DataFrame, set[int]]:
    """A legal 15-man squad (ids 1-15, 1 point per GW each, £5.0m each, all different clubs) plus candidates."""
    shape = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
    rows = [
        {"id": i + 1, "position": pos, "team": i + 1, "cost": 50, "availability": 1.0, 10: 1.0, 11: 1.0}
        for i, pos in enumerate(shape)
    ]
    return pd.DataFrame(rows).set_index("id"), set(range(1, 16))


def add(players: pd.DataFrame, pid: int, points: float, **row) -> pd.DataFrame:
    """Add a candidate MID (unless overridden) predicted to score `points` in each gameweek."""
    base = {"position": "MID", "team": 99, "cost": 50, "availability": 1.0, 10: points, 11: points}
    return pd.concat([players, pd.DataFrame([base | row], index=[pid])])


def test_no_transfer_keeps_the_squad() -> None:
    players, current = universe()
    result = best_squad(players, current, budget=750, n_transfers=0, max_per_club=3)
    assert result["squad"] == current and result["in"] == set()
    assert round(result["points"], 6) == 2 * (11 + 1)  # 11 starters + captain bonus, for 2 gameweeks


def test_buys_the_better_player_it_can_afford() -> None:
    players, current = universe()
    players = add(players, 100, points=8.0)
    result = best_squad(players, current, budget=750, n_transfers=1, max_per_club=3)
    assert result["in"] == {100} and len(result["out"]) == 1
    assert players.loc[list(result["out"]), "position"].item() == "MID"  # like-for-like position


def test_budget_is_respected() -> None:
    players, current = universe()
    players = add(players, 100, cost=60, points=8.0)  # £1.0m more than anyone we could sell
    players = add(players, 200, points=2.0)  # affordable, legal fallback
    assert best_squad(players, current, budget=750, n_transfers=1, max_per_club=3)["in"] == {200}
    assert best_squad(players, current, budget=760, n_transfers=1, max_per_club=3)["in"] == {
        100
    }  # with £1.0m in the bank


def test_max_three_per_club() -> None:
    players, current = universe()
    players.loc[[8, 9, 10], "team"] = 50  # already 3 midfielders from club 50
    players = add(players, 100, team=50, points=8.0)  # a 4th from club 50: only legal if one of them is sold
    players = add(players, 200, points=2.0)
    result = best_squad(players, current, budget=750, n_transfers=1, max_per_club=3)
    squad = players.loc[list(result["squad"])]
    assert (squad["team"].value_counts() <= 3).all()
    assert result["in"] == {100} and len(result["out"] & {8, 9, 10}) == 1  # sells a club-50 MID to make room


def test_unavailable_players_are_never_bought() -> None:
    players, current = universe()
    # Even with (artificially) huge predicted points, a ruled-out player is off limits.
    players = add(players, 100, availability=0.0, points=50.0)
    players = add(players, 200, points=2.0)
    result = best_squad(players, current, budget=750, n_transfers=1, max_per_club=3)
    assert 100 not in result["squad"] and result["in"] == {200}


def test_exactly_n_transfers_with_no_legal_option_returns_none() -> None:
    players, current = universe()
    players = add(players, 100, availability=0.0, points=50.0)  # the only candidate is ruled out
    assert best_squad(players, current, budget=750, n_transfers=1, max_per_club=3) is None


def test_impossible_squad_returns_none() -> None:
    players, current = universe()
    assert best_squad(players, current, budget=100, n_transfers=0, max_per_club=3) is None


def test_estimate_free_transfers() -> None:
    gw = lambda event, transfers: {"event": event, "event_transfers": transfers}  # noqa: E731
    # GW1 free for all -> 1. GW2 none -> 2. GW3 one -> 2. GW4 three (a hit) -> 0, +1 = 1.
    assert estimate_free_transfers([gw(1, 0), gw(2, 0), gw(3, 1), gw(4, 3)], [], max_free=5) == 1
    # Rolls over, capped at 5.
    assert estimate_free_transfers([gw(e, 0) for e in range(1, 10)], [], max_free=5) == 5
    # A wildcard week's transfers don't use free ones.
    assert estimate_free_transfers([gw(1, 0), gw(2, 9)], [{"name": "wildcard", "event": 2}], max_free=5) == 2


def test_explain_mentions_points_and_hit_free_reasons() -> None:
    players = pd.DataFrame(
        {
            "name": ["A", "B"],
            "position": ["MID", "MID"],
            "cost": [50, 55],
            "availability": [0.5, 1.0],
            "news": ["Knee injury", ""],
            "n_home": [0, 2],
            10: [1.0, 4.0],
            11: [1.0, 3.0],
        },
        index=[1, 2],
    )
    (line,) = explain({1}, {2}, players, GWS)
    assert line.startswith("A -> B (MID): +5.0 pts over GW 10-11 (7.0 vs 2.0)")
    assert "2 home games" in line and "100% chance of playing" in line and "costs £0.5m" in line
    assert "A is doubtful (50%): Knee injury" in line


def test_hit_cost_is_applied() -> None:
    options = lambda: [{"n": 0, "points": 100.0}, {"n": 1, "points": 103.0}, {"n": 2, "points": 106.5}]  # noqa: E731
    # 1 free transfer: the 2nd costs 4, so 106.5 - 4 = 102.5 loses to 103 -> make 1 transfer.
    best = choose(opts := options(), free=1, hit_cost=4)
    assert best["n"] == 1 and [o["hit"] for o in opts] == [0, 0, 4]
    # 0 free transfers: 103 - 4 = 99 and 106.5 - 8 = 98.5 both lose to 100 -> no transfer.
    assert choose(options(), free=0, hit_cost=4)["n"] == 0
    # 2 free: no hits, take both.
    assert choose(options(), free=2, hit_cost=4)["n"] == 2


def test_ties_go_to_fewer_transfers() -> None:
    assert choose([{"n": 0, "points": 100.0}, {"n": 1, "points": 100.0}], free=1, hit_cost=4)["n"] == 0


def test_hit_margin() -> None:
    options = lambda: [{"n": 0, "points": 100.0}, {"n": 1, "points": 103.0}, {"n": 2, "points": 110.0}]  # noqa: E731
    # 1 free: 2 transfers nets 106 (110 - 4), 3 more than the free option's 103.
    assert choose(options(), free=1, hit_cost=4, hit_margin=2)["n"] == 2  # +3 beats a margin of 2
    best = choose(options(), free=1, hit_cost=4, hit_margin=4)  # +3 doesn't beat 4
    assert best["n"] == 1 and best["net"] == 103.0  # reported net is the real one
    # The margin never blocks free transfers.
    assert choose(options(), free=2, hit_cost=4, hit_margin=100)["n"] == 2
