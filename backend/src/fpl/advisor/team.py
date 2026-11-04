"""Read one FPL team from the live API: its squad, bank and transfer history (cached per day)."""

import json
from dataclasses import dataclass

from fpl.data.fetch import FPL_API, download, fetch_live


class TeamNotFound(Exception):
    pass


class SeasonNotStarted(Exception):
    pass


@dataclass
class Team:
    team_id: int
    squad: set[int]  # the 15 player ids
    bank: int        # money in the bank, tenths of £m
    history: dict    # `current` (one row per gameweek played) and `chips`


def load_team(team_id: int) -> Team:
    """Raises TeamNotFound for an unknown id, SeasonNotStarted before GW1, requests errors if FPL is down."""
    folder = fetch_live()
    events = json.loads((folder / "bootstrap-static.json").read_text(encoding="utf-8"))["events"]
    current = next((e["id"] for e in events if e["is_current"]), None)
    if current is None:
        raise SeasonNotStarted("the season has not started yet: no squad to read")

    files = {
        "picks": (f"entry/{team_id}/event/{current}/picks", folder / "entry" / f"{team_id}-gw{current}.json"),
        "history": (f"entry/{team_id}/history", folder / "entry" / f"{team_id}-history.json"),
    }
    data = {}
    for name, (endpoint, path) in files.items():
        if not download(FPL_API.format(endpoint=endpoint), path):
            raise TeamNotFound(f"FPL team {team_id} not found (or it has no team for gameweek {current})")
        data[name] = json.loads(path.read_text(encoding="utf-8"))

    picks = data["picks"]
    return Team(team_id, {p["element"] for p in picks["picks"]}, picks["entry_history"]["bank"], data["history"])
