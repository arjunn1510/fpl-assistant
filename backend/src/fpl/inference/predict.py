"""Step 7b: predicted points for every player over the next few gameweeks, from live FPL data.

Run from backend/:  uv run python -m fpl.training.final   (once, to train and save the model)
                    uv run python -m fpl.inference.predict
"""

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import yaml

from fpl.data.fetch import BACKEND, CONFIG, fetch_live, fetch_player_summaries
from fpl.features.build import build_features, feature_columns, history_columns
from fpl.training.final import MODEL

PREDICTIONS = BACKEND / "artifacts" / "predictions.csv"
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def availability(players: pd.DataFrame) -> pd.Series:
    """Chance of playing, 0-1. FPL leaves the chance empty when there is no news.

    Empty + status "a" (available) -> 1. Empty + any other status (injured, suspended, left the club) -> 0.
    shortcut: next round's chance is used for every gameweek ahead; upgrade with return dates parsed from `news`.
    """
    chance = players["chance_of_playing_next_round"] / 100
    return chance.fillna((players["status"] == "a").astype(float))


def live_rows(players: pd.DataFrame, summaries: dict[int, dict], fixtures: pd.DataFrame, gws: list[int]) -> pd.DataFrame:
    """This season's played fixtures + one row per upcoming fixture in `gws`, in the same shape as the archive."""
    info = players.set_index("id")
    past = pd.DataFrame([row for s in summaries.values() for row in s["history"]])
    past = past.merge(fixtures[["id", "team_h_difficulty", "team_a_difficulty"]], left_on="fixture", right_on="id")
    past["difficulty"] = past["team_h_difficulty"].where(past["was_home"], past["team_a_difficulty"])
    past = past.rename(columns={"round": "GW"}).assign(future=False)
    for col in ["expected_goals", "expected_assists"]:
        past[col] = past[col].astype(float)  # the API sends these as text, e.g. "0.35"

    future = pd.DataFrame([
        {"element": pid, "fixture": f["id"], "GW": f["event"], "was_home": f["is_home"],
         "difficulty": f["difficulty"], "kickoff_time": f["kickoff_time"]}
        for pid, s in summaries.items() for f in s["fixtures"] if f["event"] in gws
    ])
    future = future.assign(future=True, value=future["element"].map(info["now_cost"]))

    df = pd.concat([past, future], ignore_index=True)
    df["position"] = df["element"].map(info["element_type"]).map(POSITIONS)
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"])
    return df.assign(season="live")


def future_features(df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """Build features, then keep only upcoming fixtures, all with form as of today.

    Form is frozen: every upcoming fixture gets the features of the player's NEXT fixture, because later ones
    would otherwise "see" earlier upcoming fixtures that have no results yet. Only the fixture details change.
    """
    df = build_features(df, windows)
    future = df[df["future"]].copy()
    history = history_columns(windows)
    # build_features sorts by kickoff, so each player's smallest index is their next fixture.
    # (Not pandas' "first": it skips missing values, e.g. a new signing's empty history.)
    first_idx = future.index.to_series().groupby(future["element"]).transform("min")
    future[history] = future.loc[first_idx, history].to_numpy()
    return future


def per_gameweek(future: pd.DataFrame, players: pd.DataFrame, gws: list[int], limited_games: int) -> pd.DataFrame:
    """One row per (player, gameweek). Double gameweek: points summed. Blank gameweek: 0 points, 0 fixtures."""
    grid = pd.MultiIndex.from_product([players["id"], gws], names=["element", "GW"])
    by_gw = future.groupby(["element", "GW"]).agg(n_fixtures=("fixture", "size"), n_home=("was_home", "sum"), pred_points=("pred", "sum"))
    out = by_gw.reindex(grid, fill_value=0).reset_index()

    # Per-player facts, taken from the next fixture (frozen form) or 0 if the player has no fixture ahead.
    form = future.groupby("element")[["minutes_avg3", "games_before"]].first()
    p = players.set_index("id")
    out = out.join(form, on="element").join(p[["web_name", "team", "now_cost", "status", "news", "availability"]], on="element")
    out["position"] = out["element"].map(p["element_type"]).map(POSITIONS)
    out["price"] = out.pop("now_cost") / 10
    out["pred_points"] = (out["pred_points"] * out["availability"]).round(2)
    out["exp_minutes"] = (out.pop("minutes_avg3").fillna(0) * out["availability"]).round(0)
    out["limited_data"] = out["games_before"].fillna(0) < limited_games
    return out.rename(columns={"web_name": "name"}).drop(columns="games_before")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    windows, settings = config["rolling_windows"], config["predict"]
    if not MODEL.exists():
        raise FileNotFoundError(f"{MODEL} not found: run `uv run python -m fpl.training.final` first")

    folder = fetch_live()
    boot = load_json(folder / "bootstrap-static.json")
    players = pd.DataFrame(boot["elements"])
    players["availability"] = availability(players)
    next_gw = next(e["id"] for e in boot["events"] if e["is_next"])
    gws = list(range(next_gw, min(next_gw + settings["horizon"], 39)))

    print(f"fetching {len(players)} player histories (cached per day; first run takes a few minutes)...")
    summary_dir = fetch_player_summaries(folder, players["id"].tolist())
    summaries = {pid: load_json(summary_dir / f"{pid}.json") for pid in players["id"]}
    fixtures = pd.read_json(folder / "fixtures.json")

    future = future_features(live_rows(players, summaries, fixtures, gws), windows)
    model = lgb.Booster(model_file=MODEL)
    future["pred"] = model.predict(future[feature_columns(windows)])

    out = per_gameweek(future, players, gws, settings["limited_data_games"])
    out.to_csv(PREDICTIONS, index=False)
    print(f"saved {len(out)} rows ({len(players)} players x GW {gws}) to {PREDICTIONS}")

    total = out.groupby(["name", "position", "price", "availability"])["pred_points"].sum()
    print(f"\nTop 15 by predicted points over GW {gws[0]}-{gws[-1]}:")
    print(total.sort_values(ascending=False).head(15).round(1).to_string())


if __name__ == "__main__":
    main()
