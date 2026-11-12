"""Step 13b: would following the advice have scored points? Replay a past season week by week.

Run from backend/:  uv run python -m fpl.advisor.backtest [--season 2024-25]   (~15 min: 2 x 37 x 3 solver runs)

Three managers start from the same GW1 squad (the advisor's own pick) and are scored on REAL points:
  advisor       model predictions, 0-2 transfers a week (with hits), best XI and captain
  no transfers  model predictions for XI and captain, but the GW1 squad is kept all season
  last-5        the same optimiser, but "average of the last 5 games" as the predictions
The model is trained only on seasons before the replayed one, like a backtest fold.
"""

import argparse
from collections.abc import Callable

import numpy as np
import pandas as pd
import yaml

from fpl.advisor.transfers import best_squad, recommend, wide
from fpl.advisor.xi import MIN_OUTFIELD, best_xi
from fpl.data.fetch import BACKEND, CONFIG
from fpl.features.build import TARGET, build_features, feature_columns, history_columns, load_history
from fpl.training.train import make_lgbm

BUDGET = 1000  # £100.0m, in tenths
LAST_GW = 38
HORIZON = 3


def window_rows(df: pd.DataFrame, gw: int, windows: list[int]) -> pd.DataFrame:
    """Fixtures in GW gw..gw+2, with form frozen at each player's first fixture in the window (as in live use).

    Later fixtures would otherwise "see" results from inside the window, which you don't have when deciding.
    `df` must come from build_features (sorted by kickoff, so a player's smallest index is their next fixture).
    """
    rows = df[(df["GW"] >= gw) & (df["GW"] < gw + HORIZON)].copy()
    frozen = history_columns(windows) + ["price"]  # today's price too: future price changes aren't known yet
    first = rows.index.to_series().groupby(rows["element"]).transform("min")
    rows[frozen] = rows.loc[first, frozen].to_numpy()
    return rows


def players_table(rows: pd.DataFrame, pred: pd.Series, squad: set[int], last_info: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Shape predictions like predictions.csv and reuse `wide` from the live advisor.

    Squad players with no fixture left in the window (sold abroad, released) stay in the table with 0 points
    and 0 availability, so the solver can sell them.
    """
    long = rows.assign(pred_points=pred, n_home=rows["was_home"]).groupby(["element", "GW"]).agg(
        pred_points=("pred_points", "sum"), n_home=("n_home", "sum"),
    ).reset_index()
    info = rows.groupby("element")[["name", "position", "team", "price"]].first()
    gone = [i for i in squad if i not in info.index]
    info = pd.concat([info.assign(availability=1.0), last_info.loc[gone].assign(availability=0.0)])
    gws = sorted(rows["GW"].unique().tolist())
    grid = pd.MultiIndex.from_product([info.index, gws], names=["element", "GW"])
    long = long.set_index(["element", "GW"]).reindex(grid, fill_value=0).reset_index()  # blank gameweek: 0
    return wide(long.join(info.assign(news=""), on="element"))


def gw_points(lineup: pd.DataFrame, actual: pd.DataFrame) -> int:
    """Real points for one gameweek, with FPL's automatic substitutions.

    `lineup`: best_xi output (role, captain, vice_captain, position), index = player id.
    `actual`: index = player id, columns total_points and minutes (doubles summed, blanks missing = 0).
    A starter with 0 minutes is replaced by the first bench player in order who played and keeps the formation
    legal (the bench GK only replaces the GK). If the captain didn't play, the vice-captain's points are doubled.
    """
    pts = actual["total_points"].reindex(lineup.index, fill_value=0)
    played = actual["minutes"].reindex(lineup.index, fill_value=0) > 0
    xi = list(lineup.index[lineup["role"] == "XI"])
    bench = [lineup.index[lineup["role"] == r][0] for r in ["bench GK", "bench 1", "bench 2", "bench 3"]]
    pos = lineup["position"]

    for starter in [s for s in xi if not played[s]]:
        for sub in bench:
            if not played[sub] or (pos[sub] == "GK") != (pos[starter] == "GK"):
                continue
            after = [p for p in xi if p != starter] + [sub]
            if all(sum(pos[p] == k for p in after) >= n for k, n in MIN_OUTFIELD.items()):
                xi, bench = after, [b for b in bench if b != sub]
                break

    captain = lineup.index[lineup["captain"]][0]
    vice = lineup.index[lineup["vice_captain"]][0]
    doubled = captain if played[captain] else vice if played[vice] and vice in xi else None
    return int(sum(pts[p] for p in xi) + (pts[doubled] if doubled is not None else 0))


def simulate(df: pd.DataFrame, predict: Callable[[pd.DataFrame], np.ndarray], start: set[int], start_bank: int,
             windows: list[int], settings: dict, transfers: bool, label: str) -> pd.DataFrame:
    """Play one manager through the season. Returns one row per gameweek."""
    actual = df.groupby(["element", "GW"])[[TARGET, "minutes"]].sum()
    squad, bank, free, log = set(start), start_bank, 1, []
    for gw in range(1, LAST_GW + 1):
        rows = window_rows(df, gw, windows)
        last_info = df[df["GW"] <= gw].groupby("element")[["name", "position", "team", "price"]].last()
        players, gws = players_table(rows, pd.Series(predict(rows), index=rows.index), squad, last_info)

        n, hit = 0, 0
        if transfers and gw > 1:  # GW1 is the starting pick, before any transfers
            _, best = recommend(players, squad, bank, free, settings)
            budget = int(players.loc[list(squad), "cost"].sum()) + bank
            n, hit, squad = best["n"], best["hit"], best["squad"]
            bank = budget - int(players.loc[list(squad), "cost"].sum())
            free = min(settings["max_free"], max(0, free - n) + 1)

        this_gw = players.loc[list(squad)].rename(columns={gws[0]: "pred_points"})[["position", "pred_points", "availability"]]
        lineup = best_xi(this_gw)
        score = gw_points(lineup, actual.xs(gw, level="GW"))
        log.append({"manager": label, "GW": gw, "points": score, "transfers": n, "hit": hit, "net": score - hit})
        print(f"{label:>12} GW{gw:>2}: {score:>3} pts, {n} transfer(s), hit -{hit}")
    return pd.DataFrame(log)


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    folds = {f["valid"]: f["train"] for f in config["split"]["folds"]}
    parser = argparse.ArgumentParser(description="Replay a past season following the advice.")
    parser.add_argument("--season", default=list(folds)[-1], choices=list(folds), help="a validation season")
    season = parser.parse_args().season
    windows, settings, features = config["rolling_windows"], config["transfers"], feature_columns(config["rolling_windows"])

    df = build_features(load_history([*folds[season], season]), windows)
    train, play = df[df["season"] != season], df[df["season"] == season]
    model = make_lgbm(config["lgbm"], config["seed"]).fit(train[features], train[TARGET])
    print(f"model trained on {folds[season]}, replaying {season}")

    def model_points(rows: pd.DataFrame) -> np.ndarray:
        return model.predict(rows[features])

    def last5_points(rows: pd.DataFrame) -> np.ndarray:
        return rows["points_avg5"].fillna(0).to_numpy()

    # Starting squad: the advisor's best 15 for GW1-3 within £100m, from no squad at all.
    rows = window_rows(play, 1, windows)
    players, _ = players_table(rows, pd.Series(model_points(rows), index=rows.index), set(), pd.DataFrame())
    first = best_squad(players, set(), BUDGET, 0, settings["max_per_club"])
    if first is None:
        raise SystemExit("error: no legal starting squad found")
    start, bank = first["squad"], BUDGET - int(players.loc[list(first["squad"]), "cost"].sum())
    print("starting squad: " + ", ".join(sorted(players.loc[list(start), "name"])))

    runs = [
        simulate(play, model_points, start, bank, windows, settings, transfers=True, label="advisor"),
        simulate(play, model_points, start, bank, windows, settings, transfers=False, label="no transfers"),
        simulate(play, last5_points, start, bank, windows, settings, transfers=True, label="last-5"),
    ]
    log = pd.concat(runs, ignore_index=True)
    out = BACKEND / "artifacts" / f"backtest_{season}.csv"
    log.to_csv(out, index=False)

    summary = log.groupby("manager", sort=False).agg(points=("points", "sum"), hits=("hit", "sum"), net=("net", "sum"),
                                                     transfers=("transfers", "sum"))
    print(f"\n=== {season} replay (real points, auto-subs, hits deducted) ===")
    print(summary.to_string())
    print(f"\nsaved per-gameweek log to {out}")


if __name__ == "__main__":
    main()
