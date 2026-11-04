"""Step 9: should you make a transfer? Best 0, 1 or 2 transfers over the next 3 gameweeks, with reasons.

Run from backend/:  uv run python -m fpl.advisor.transfers --team <id> [--free-transfers N]
(needs artifacts/predictions.csv from `uv run python -m fpl.inference.predict`)

How: integer programming (pulp). Every player gets yes/no variables ("in my squad?", "starting in GW n?",
"captain in GW n?"); the solver finds the choice with the most predicted points that obeys every FPL rule.
"""

import argparse
import json

import pandas as pd
import pulp
import yaml

from fpl.advisor.xi import MIN_OUTFIELD, SQUAD_SHAPE, fetch_picks
from fpl.data.fetch import CONFIG, FPL_API, download, fetch_live
from fpl.inference.predict import PREDICTIONS


def estimate_free_transfers(history: list[dict], chips: list[dict], max_free: int) -> int:
    """Free transfers available for the next gameweek, replayed from the team's transfer history.

    Rules: 1 free transfer per gameweek, unused ones roll over up to `max_free`. Transfers before a team's first
    gameweek are unlimited, and wildcard / free hit weeks don't use any. Extra transfers cost a hit and leave 0.
    shortcut: ignores one-off FPL gifts (e.g. extra transfers for AFCON); that's what --free-transfers is for.
    """
    chip_gws = {c["event"] for c in chips if c["name"] in ("wildcard", "freehit")}
    free = 0
    for i, gw in enumerate(history):  # one row per gameweek played, oldest first
        if i > 0 and gw["event"] not in chip_gws:
            free = max(0, free - gw["event_transfers"])
        free = min(max_free, free + 1)  # the next gameweek's new free transfer
    return free


def best_squad(players: pd.DataFrame, current: set[int], budget: int, n_transfers: int, max_per_club: int) -> dict | None:
    """Best squad reachable with exactly `n_transfers`, scored as predicted XI points (captain doubled) summed over
    the gameweeks. `players`: index = player id, columns position/team/cost (tenths of £m)/availability, plus
    one predicted-points column per gameweek (int column names). Returns None if no squad fits the rules.
    """
    gws = [c for c in players.columns if isinstance(c, int)]
    ids = players.index.tolist()
    p = players
    prob = pulp.LpProblem("fpl_transfers", pulp.LpMaximize)
    squad = prob.add_variable_dict("squad", ids, cat="Binary")
    start = prob.add_variable_dict("start", (ids, gws), cat="Binary")  # keys: (player, gameweek)
    capt = prob.add_variable_dict("capt", (ids, gws), cat="Binary")

    # Points: starters score once, the captain scores again (doubled).
    prob += pulp.lpSum(p.at[i, g] * (start[i, g] + capt[i, g]) for i in ids for g in gws)

    for pos, n in SQUAD_SHAPE.items():
        prob += pulp.lpSum(squad[i] for i in ids if p.at[i, "position"] == pos) == n
    for team in p["team"].unique():
        prob += pulp.lpSum(squad[i] for i in ids if p.at[i, "team"] == team) <= max_per_club
    prob += pulp.lpSum(p.at[i, "cost"] * squad[i] for i in ids) <= budget
    prob += pulp.lpSum(squad[i] for i in ids if i in current) == len(current) - n_transfers
    for i in ids:
        if i not in current and p.at[i, "availability"] == 0:
            prob += squad[i] == 0  # never buy a player who is ruled out

    for g in gws:
        prob += pulp.lpSum(start[i, g] for i in ids) == 11
        prob += pulp.lpSum(start[i, g] for i in ids if p.at[i, "position"] == "GK") == 1
        for pos, n in MIN_OUTFIELD.items():
            prob += pulp.lpSum(start[i, g] for i in ids if p.at[i, "position"] == pos) >= n
        prob += pulp.lpSum(capt[i, g] for i in ids) == 1
        for i in ids:
            prob += start[i, g] <= squad[i]
            prob += capt[i, g] <= start[i, g]

    stats = prob.solve(pulp.HiGHS(msg=False, timeLimit=120))
    if stats.status_str != "Optimal":  # infeasible (e.g. budget), or the time limit hit before a proven best
        return None
    chosen = {i for i in ids if squad[i].value() > 0.5}  # binaries come back as floats like 0.9999999
    return {"points": stats.objective, "squad": chosen, "out": current - chosen, "in": chosen - current}


def choose(options: list[dict], free: int, hit_cost: int) -> dict:
    """Charge each option (`n` transfers, `points`) its hit, and return the one with the most points after hits.

    Ties go to fewer transfers: a free transfer saved is worth something the model doesn't count.
    """
    for o in options:
        o["hit"] = hit_cost * max(0, o["n"] - free)
        o["net"] = o["points"] - o["hit"]
    return max(options, key=lambda o: (round(o["net"], 1), -o["n"]))


def explain(out_ids: set[int], in_ids: set[int], players: pd.DataFrame, gws: list[int]) -> list[str]:
    """One plain-English line per transfer, pairing outs and ins of the same position."""
    p = players.assign(total=players[gws].sum(axis=1))
    lines = []
    for pos in SQUAD_SHAPE:
        outs = p.loc[[i for i in out_ids if p.at[i, "position"] == pos]].sort_values("total")
        ins = p.loc[[i for i in in_ids if p.at[i, "position"] == pos]].sort_values("total")
        for (_, a), (_, b) in zip(outs.iterrows(), ins.iterrows()):
            reasons = [f"{b['total'] - a['total']:+.1f} pts over GW {gws[0]}-{gws[-1]} ({b['total']:.1f} vs {a['total']:.1f})",
                       f"{int(b['n_home'])} home game{'s' * (b['n_home'] != 1)}",
                       f"{b['availability']:.0%} chance of playing",
                       f"{'costs' if b['cost'] >= a['cost'] else 'saves'} £{abs(b['cost'] - a['cost']) / 10:.1f}m"]
            if a["availability"] < 1:
                reasons.append(f"{a['name']} is doubtful ({a['availability']:.0%}): {a['news']}")
            lines.append(f"{a['name']} -> {b['name']} ({pos}): " + "; ".join(reasons))
    return lines


def wide(preds: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """predictions.csv (one row per player per GW) -> one row per player, one points column per GW."""
    gws = sorted(preds["GW"].unique().tolist())
    points = preds.pivot(index="element", columns="GW", values="pred_points")
    points.columns = [int(c) for c in points.columns]
    info = preds.groupby("element").agg(name=("name", "first"), position=("position", "first"), team=("team", "first"),
                                        price=("price", "first"), availability=("availability", "first"),
                                        news=("news", "first"), n_home=("n_home", "sum"))
    info["cost"] = (info.pop("price") * 10).round().astype(int)
    info["news"] = info["news"].fillna("")
    return info.join(points), gws


def main() -> None:
    parser = argparse.ArgumentParser(description="Best 0-2 transfers over the next gameweeks.")
    parser.add_argument("--team", type=int, required=True, help="your FPL team id (from the URL of your points page)")
    parser.add_argument("--free-transfers", type=int, help="override the estimated number of free transfers")
    args = parser.parse_args()
    settings = yaml.safe_load(CONFIG.read_text())["transfers"]
    if args.team <= 0:
        parser.error("--team must be a positive number")
    if args.free_transfers is not None and not 0 <= args.free_transfers <= settings["max_free"]:
        parser.error(f"--free-transfers must be between 0 and {settings['max_free']}")
    if not PREDICTIONS.exists():
        raise SystemExit(f"error: {PREDICTIONS} not found: run `uv run python -m fpl.inference.predict` first")

    folder = fetch_live()
    events = json.loads((folder / "bootstrap-static.json").read_text(encoding="utf-8"))["events"]
    current_gw = next((e["id"] for e in events if e["is_current"]), None)
    if current_gw is None:
        raise SystemExit("error: the season has not started yet: no squad to read")
    try:
        picks = fetch_picks(args.team, current_gw, folder)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    history_path = folder / "entry" / f"{args.team}-history.json"
    download(FPL_API.format(endpoint=f"entry/{args.team}/history"), history_path)
    history = json.loads(history_path.read_text(encoding="utf-8"))

    free = args.free_transfers
    if free is None:
        free = estimate_free_transfers(history["current"], history["chips"], settings["max_free"])
    players, gws = wide(pd.read_csv(PREDICTIONS))
    current = {p["element"] for p in picks["picks"]}
    bank = picks["entry_history"]["bank"]
    # shortcut: selling price = current price (the real one needs your login); upgrade with an authenticated API call.
    budget = int(players.loc[list(current), "cost"].sum()) + bank

    print(f"Team {args.team}: bank £{bank / 10:.1f}m, {free} free transfer(s) (estimated unless overridden), "
          f"looking at GW {gws[0]}-{gws[-1]}\n")
    options = []
    for n in range(settings["max_transfers"] + 1):
        result = best_squad(players, current, budget, n, settings["max_per_club"])
        if result is None:
            print(f"{n} transfer(s): no valid squad (budget or club limits)")
            continue
        options.append(result | {"n": n})

    best = choose(options, free, settings["hit_cost"])
    base = options[0]["points"]  # 0 transfers is always possible: the current squad already fits the rules
    print("transfers | predicted XI points | hit | net  | vs no transfer")
    for o in options:
        print(f"{o['n']:>9} | {o['points']:>19.1f} | {-o['hit']:>3} | {o['net']:>4.1f} | {o['net'] - base:+.1f}")
    print()
    if best["n"] == 0:
        print("Recommendation: no transfer. Nothing beats your current squad over these gameweeks; save the transfer.")
        return
    hit = f" after the -{best['hit']} hit" if best["hit"] else ""
    print(f"Recommendation: {best['n']} transfer(s), {best['net'] - base:+.1f} pts over GW {gws[0]}-{gws[-1]}{hit}.")
    for line in explain(best["out"], best["in"], players, gws):
        print("  " + line)
    print("\n(Form is frozen at today's value; only fixtures change across the gameweeks.)")


if __name__ == "__main__":
    main()
