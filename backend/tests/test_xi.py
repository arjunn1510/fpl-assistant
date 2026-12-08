import pandas as pd
import pytest

from fpl.advisor.xi import best_xi


def squad(points: dict[str, list[float]], unavailable: tuple[str, ...] = ()) -> pd.DataFrame:
    rows = [
        {
            "name": f"{pos}{i}",
            "position": pos,
            "pred_points": p,
            "availability": 0.0 if f"{pos}{i}" in unavailable else 1.0,
        }
        for pos, ps in points.items()
        for i, p in enumerate(ps)
    ]
    return pd.DataFrame(rows)


# Forwards and midfielders score most, defenders least: a naive "top 10" would field only 2-3 defenders.
POINTS = {"GK": [4, 3], "DEF": [1, 1.5, 2, 0.5, 0.2], "MID": [6, 5, 7, 4, 3], "FWD": [8, 9, 6]}


def test_formation_is_valid_and_best() -> None:
    out = best_xi(squad(POINTS))
    xi = out[out["role"] == "XI"]
    counts = xi["position"].value_counts()
    assert len(xi) == 11 and counts["GK"] == 1 and counts["DEF"] >= 3 and counts["MID"] >= 2 and counts["FWD"] >= 1
    # Forced: GK0 and the 3 best DEF (2, 1.5, 1), even though MID4 (3 pts) outscores them.
    # The other 7 places go to the best 7 of the remaining MID/FWD/DEF: every FWD and MID0-3; MID4 is benched.
    assert set(xi["name"]) == {"GK0", "DEF0", "DEF1", "DEF2", "MID0", "MID1", "MID2", "MID3", "FWD0", "FWD1", "FWD2"}


def test_bench_order() -> None:
    out = best_xi(squad(POINTS))
    bench = out[out["role"] != "XI"].set_index("role")["name"]
    assert bench["bench GK"] == "GK1"
    assert [bench["bench 1"], bench["bench 2"], bench["bench 3"]] == ["MID4", "DEF3", "DEF4"]  # best sub first


def test_captain_and_vice_are_different_available_starters() -> None:
    # The top scorer (FWD1, 9 pts) is ruled out, so the next two best starters get the armbands.
    out = best_xi(squad(POINTS, unavailable=("FWD1",)))
    captain, vice = out[out["captain"]], out[out["vice_captain"]]
    assert captain["name"].item() == "FWD0" and vice["name"].item() == "MID2"
    assert (captain["role"].item(), vice["role"].item()) == ("XI", "XI")


def test_rejects_wrong_squad_shape() -> None:
    with pytest.raises(ValueError, match="squad must be"):
        best_xi(squad({"GK": [1], "DEF": [1] * 5, "MID": [1] * 5, "FWD": [1] * 4}))
