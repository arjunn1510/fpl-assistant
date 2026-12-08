"""Download raw data, cache it under backend/data/raw/, and check it has the columns we need."""

from datetime import date
from pathlib import Path

import pandas as pd
import requests
import yaml

BACKEND = Path(__file__).resolve().parents[3]
RAW = BACKEND / "data" / "raw"
CONFIG = BACKEND / "configs" / "train.yaml"

VAASTAV = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/{file}"
FPL_API = "https://fantasy.premierleague.com/api/{endpoint}/"
TIMEOUT = (10, 60)  # connect, read (seconds)
HEADERS = {"User-Agent": "fpl-learning-project"}  # the FPL API sometimes rejects requests with no User-Agent

# Columns the pipeline relies on. If the archive renames one, we fail here, loudly, instead of
# training on silently missing data.
REQUIRED = {
    "merged_gw.csv": {
        "GW",
        "element",
        "name",
        "position",
        "team",
        "opponent_team",
        "was_home",
        "kickoff_time",
        "fixture",
        "minutes",
        "starts",
        "total_points",
        "value",
        "expected_goals",
        "expected_assists",
    },
    "fixtures.csv": {"id", "event", "team_h", "team_a", "team_h_difficulty", "team_a_difficulty"},
}


def download(url: str, path: Path) -> bool:
    """Save url to path unless it is already cached. Returns False if the file does not exist upstream."""
    if path.exists():
        return True
    resp = requests.get(url, timeout=TIMEOUT, headers=HEADERS)
    if resp.status_code == 404:
        return False
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return True


def read_season(path: Path) -> pd.DataFrame:
    """Older archive files are Latin-1 encoded, newer ones UTF-8."""
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def validate(df: pd.DataFrame, file: str, season: str) -> None:
    missing = REQUIRED[file] - set(df.columns)
    if missing:
        raise ValueError(f"{season}/{file} is missing required columns: {sorted(missing)}")


def fetch_history(seasons: list[str]) -> None:
    """Past seasons never change, so they are cached forever."""
    for season in seasons:
        for file in REQUIRED:
            path = RAW / "vaastav" / season / file
            if not download(VAASTAV.format(season=season, file=file), path):
                raise FileNotFoundError(f"{season}/{file} is not in the archive")
            validate(read_season(path), file, season)


def fetch_live() -> Path:
    """Live data changes every week, so the cache folder is dated: one download per day at most."""
    folder = RAW / "api" / date.today().isoformat()
    for endpoint in ["bootstrap-static", "fixtures"]:
        download(FPL_API.format(endpoint=endpoint), folder / f"{endpoint}.json")
    return folder


def fetch_player_summaries(folder: Path, player_ids: list[int]) -> Path:
    """This season's match-by-match history and upcoming fixtures, one file per player (~700 requests, once a day)."""
    out = folder / "element-summary"
    for player_id in player_ids:
        if not download(FPL_API.format(endpoint=f"element-summary/{player_id}"), out / f"{player_id}.json"):
            raise FileNotFoundError(f"FPL API has no element-summary for player {player_id}")
    return out


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    fetch_history(config["history_seasons"])
    for season in config["history_seasons"]:
        df = read_season(RAW / "vaastav" / season / "merged_gw.csv")
        print(f"{season}: {len(df):>6} rows, {df['element'].nunique()} players, GW {df['GW'].min()}-{df['GW'].max()}")

    folder = fetch_live()
    boot = pd.read_json(folder / "bootstrap-static.json", typ="series")
    fixtures = pd.read_json(folder / "fixtures.json")
    print(f"live: {len(boot['elements'])} players, {len(boot['teams'])} teams, {len(fixtures)} fixtures")
    print("all required columns present")


if __name__ == "__main__":
    main()
