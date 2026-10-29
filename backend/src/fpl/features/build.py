"""Turn raw fixture rows into model inputs, using ONLY information from earlier gameweeks.

Run from backend/:  uv run python -m fpl.features.build
"""

import pandas as pd
import yaml

from fpl.data.fetch import CONFIG, RAW, read_season

TARGET = "total_points"

# Raw stats we average over recent fixtures, and the short names used in feature columns.
ROLLING = {"total_points": "points", "minutes": "minutes", "expected_goals": "xg", "expected_assists": "xa"}

# Known before kickoff for this exact fixture, so no shifting needed.
STATIC = ["difficulty", "was_home", "price", "position"]


def history_columns(windows: list[int]) -> list[str]:
    """Features computed from past fixtures."""
    rolling = [f"{name}_avg{w}" for name in ROLLING.values() for w in windows]
    return rolling + ["minutes_last", "starts_last3", "games_before"]


def feature_columns(windows: list[int]) -> list[str]:
    return history_columns(windows) + STATIC


def load_history(seasons: list[str]) -> pd.DataFrame:
    """Stack the seasons into one table and attach each fixture's difficulty for the player's team."""
    frames = []
    for season in seasons:
        gw = read_season(RAW / "vaastav" / season / "merged_gw.csv")
        fx = read_season(RAW / "vaastav" / season / "fixtures.csv")
        gw = gw.merge(
            fx[["id", "team_h_difficulty", "team_a_difficulty"]], left_on="fixture", right_on="id", how="left"
        )
        frames.append(gw.assign(season=season))
    df = pd.concat(frames, ignore_index=True)

    df = df[df["position"] != "AM"]  # 2024-25 Assistant Manager chip rows are managers, not players
    # FPL difficulty is given per side, so pick the one for the player's own team.
    df["difficulty"] = df["team_h_difficulty"].where(df["was_home"], df["team_a_difficulty"])
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"])
    return df.sort_values(["season", "element", "kickoff_time"]).reset_index(drop=True)


def build_features(df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """Add feature columns. Each row only sees gameweeks strictly before its own.

    shortcut: form resets every season (players are tracked by the per-season `element` id),
    so early-season rows have short or empty history; upgrade by joining a stable cross-season id.
    """
    # Rolling windows depend on row order, so sort here rather than trusting the caller.
    df = df.sort_values(["season", "element", "kickoff_time"]).reset_index(drop=True)
    player = df.groupby(["season", "element"])

    # shift(1) moves every value down one row, so a fixture never sees its own result.
    for col, name in ROLLING.items():
        past = player[col].shift(1)
        for w in windows:
            df[f"{name}_avg{w}"] = past.groupby([df["season"], df["element"]]).transform(
                lambda s: s.rolling(w, min_periods=1).mean()
            )
    df["minutes_last"] = player["minutes"].shift(1)
    df["starts_last3"] = (
        player["starts"].shift(1).groupby([df["season"], df["element"]]).transform(lambda s: s.rolling(3, min_periods=1).sum())
    )
    df["games_before"] = player.cumcount()  # how much history the row has; feeds the "limited data" flag later

    # Double gameweek: you pick your team before BOTH fixtures, so the second fixture must not see
    # the first one's result. Give every fixture in a gameweek the features of its first fixture.
    # (Not pandas' "first": it skips missing values and would copy the second fixture's features.)
    history = history_columns(windows)
    first_row = df.index.to_series().groupby([df["season"], df["element"], df["GW"]]).transform("min")
    df[history] = df.loc[first_row, history].to_numpy()

    df["was_home"] = df["was_home"].astype(int)
    df["price"] = df["value"] / 10
    df["position"] = df["position"].astype("category")
    return df


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    windows = config["rolling_windows"]
    df = build_features(load_history(config["history_seasons"]), windows)
    cols = feature_columns(windows)

    print(f"{len(df)} rows, {len(cols)} features")
    print(df.groupby("season").size().to_string())
    print("\nMissing values per feature (expected at the start of each player's season):")
    print(df[cols].isna().sum().to_string())

    top = df[df["season"] == "2025-26"].sort_values("points_avg5", ascending=False)
    print("\nExample: 2025-26 rows with the best 5-fixture form going into the game")
    print(top[["name", "GW", "points_avg5", "xg_avg5", "minutes_avg3", "difficulty", TARGET]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
