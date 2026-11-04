"""Step 8: best starting XI, bench order, captain and vice-captain for the next gameweek.

Run from backend/:  uv run python -m fpl.advisor.xi --team <your FPL team id>
(needs artifacts/predictions.csv from `uv run python -m fpl.inference.predict`)
"""

import argparse
import json

import pandas as pd

from fpl.data.fetch import FPL_API, download, fetch_live
from fpl.inference.predict import PREDICTIONS

# FPL formation rules: exactly 1 GK, and at least this many of each outfield position, 11 players in total.
MIN_OUTFIELD = {"DEF": 3, "MID": 2, "FWD": 1}
SQUAD_SHAPE = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}


def best_xi(squad: pd.DataFrame) -> pd.DataFrame:
    """Pick the XI with the most predicted points, then order the bench and choose the captains.

    Exact, not a guess: the top 3 DEF / 2 MID / 1 FWD must be in any best XI, and the 4 free outfield
    places then go to the highest scorers left. Returns the squad with `role`, `captain`, `vice_captain`.
    """
    shape = squad["position"].value_counts().to_dict()
    if shape != SQUAD_SHAPE:
        raise ValueError(f"squad must be {SQUAD_SHAPE}, got {shape}")

    ranked = squad.sort_values("pred_points", ascending=False)
    gks, outfield = ranked[ranked["position"] == "GK"], ranked[ranked["position"] != "GK"]
    must = pd.concat([outfield[outfield["position"] == pos].head(n) for pos, n in MIN_OUTFIELD.items()])
    free = outfield.drop(must.index).head(10 - len(must))
    starters = pd.concat([gks.head(1), must, free])
    # FPL bench: the spare GK has its own slot; outfield subs in order, best first (they come on first).
    bench = pd.concat([gks.iloc[1:], outfield[~outfield.index.isin(starters.index)]])

    out = pd.concat([starters.assign(role="XI"), bench.assign(role=["bench GK", "bench 1", "bench 2", "bench 3"])])
    # Captain: best predicted starter who is not ruled out. Points are already scaled by availability,
    # so a doubtful star only wins if his reduced score is still the highest.
    available = starters[starters["availability"] > 0].sort_values("pred_points", ascending=False)
    if len(available) < 2:
        raise ValueError("fewer than 2 available starters: cannot pick a captain and vice-captain")
    captain, vice = available.index[:2]
    out["captain"], out["vice_captain"] = out.index == captain, out.index == vice
    return out


def fetch_picks(team_id: int, gw: int, folder) -> dict:
    """A team's picks for gameweek `gw`: `picks` (the 15 players) and `entry_history` (bank, value). Cached per day."""
    path = folder / "entry" / f"{team_id}-gw{gw}.json"
    if not download(FPL_API.format(endpoint=f"entry/{team_id}/event/{gw}/picks"), path):
        raise ValueError(f"FPL team {team_id} not found (or it has no team for gameweek {gw})")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Best XI and captain for the next gameweek.")
    parser.add_argument("--team", type=int, required=True, help="your FPL team id (from the URL of your points page)")
    team_id = parser.parse_args().team
    if team_id <= 0:
        parser.error("--team must be a positive number")
    if not PREDICTIONS.exists():
        raise FileNotFoundError(f"{PREDICTIONS} not found: run `uv run python -m fpl.inference.predict` first")

    folder = fetch_live()
    events = json.loads((folder / "bootstrap-static.json").read_text(encoding="utf-8"))["events"]
    current = next((e["id"] for e in events if e["is_current"]), None)
    if current is None:
        raise ValueError("the season has not started yet: no squad to read")

    preds = pd.read_csv(PREDICTIONS)
    next_gw = preds["GW"].min()
    try:
        squad = preds[(preds["GW"] == next_gw) & preds["element"].isin([p["element"] for p in fetch_picks(team_id, current, folder)["picks"]])]
        result = best_xi(squad.set_index("element"))
    except ValueError as e:
        raise SystemExit(f"error: {e}")

    # Display: XI as GK, DEF, MID, FWD; the bench stays in substitution order from best_xi.
    is_xi = result["role"] == "XI"
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    result = pd.concat([result[is_xi].sort_values("position", key=lambda s: s.map(order)), result[~is_xi]])
    result["news"] = result["news"].fillna("")
    result["C"] = result["captain"].map({True: "C"}).fillna(result["vice_captain"].map({True: "V"})).fillna("")
    cols = ["role", "C", "name", "position", "pred_points", "availability", "exp_minutes", "n_fixtures", "news"]
    print(f"Team {team_id}, gameweek {next_gw}. Formation "
          + "-".join(str(n) for n in result[result["role"] == "XI"]["position"].value_counts()[["DEF", "MID", "FWD"]]))
    print(result[cols].to_string(index=False))
    xi = result[result["role"] == "XI"]
    print(f"\npredicted XI points: {xi['pred_points'].sum() + xi.loc[xi['captain'], 'pred_points'].sum():.1f} (captain doubled)")
    doubts = xi[xi["availability"] < 1]
    if len(doubts):
        print("doubtful starters (bench 1 comes on automatically if they don't play): " + ", ".join(doubts["name"]))


if __name__ == "__main__":
    main()
