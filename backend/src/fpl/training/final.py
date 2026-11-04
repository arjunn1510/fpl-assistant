"""Step 7a: the final test (once), then train the keeper model on every complete season and save it.

Run from backend/:  uv run python -m fpl.training.final
"""

from datetime import datetime

import pandas as pd
import yaml

from fpl.data.fetch import BACKEND, CONFIG
from fpl.features.build import TARGET, build_features, feature_columns, load_history
from fpl.training.evaluate import mae_breakdown, starter_rank_corr
from fpl.training.runlog import log_run
from fpl.training.train import make_lgbm

MODEL = BACKEND / "artifacts" / "model.txt"


def complete_seasons(split: dict) -> list[str]:
    """Every season used in the backtest plus the test season."""
    seasons = {s for fold in split["folds"] for s in [*fold["train"], fold["valid"]]} | {split["test"]}
    return sorted(seasons)


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    features = feature_columns(config["rolling_windows"])
    seasons = complete_seasons(config["split"])
    test_season = config["split"]["test"]
    df = build_features(load_history(seasons), config["rolling_windows"])

    # 1. Final test: the recipe is chosen, so now (and only now) we look at the untouched season.
    train, test = df[df["season"] < test_season], df[df["season"] == test_season]
    model = make_lgbm(config["lgbm"], config["seed"]).fit(train[features], train[TARGET])
    preds = {
        "last-5 average": test["points_avg5"].fillna(train[TARGET].mean()),
        "lightgbm": pd.Series(model.predict(test[features]), index=test.index),
    }
    table = pd.DataFrame({name: mae_breakdown(test, p, TARGET) for name, p in preds.items()})
    table.loc["starter rank corr"] = {name: starter_rank_corr(test, p, TARGET) for name, p in preds.items()}
    print(f"=== FINAL TEST: train {sorted(train['season'].unique())} -> test {test_season} ===")
    print(table.to_string())

    # Calibration: the advisor ADDS predictions up, so their total should match reality.
    # An L1 model predicts the typical (median) score, which can undershoot the average.
    starters = test["minutes"] >= 60
    for label, rows in [("all players", test.index), ("60+ min players", test.index[starters])]:
        ratio = preds["lightgbm"][rows].sum() / test.loc[rows, TARGET].sum()
        print(f"calibration, {label}: predicted total / actual total = {ratio:.2f}")

    log_run(pd.DataFrame([{
        "run_at": datetime.now().isoformat(timespec="seconds"), "model": f"FINAL TEST lightgbm {config['lgbm']['objective']}",
        "train_seasons": "+".join(sorted(train["season"].unique())), "valid_season": test_season,
        "train_mae": float("nan"), "mae_overall": table.at["overall", "lightgbm"], "mae_60plus": table.at["60+", "lightgbm"],
        "starter_rank_corr": table.at["starter rank corr", "lightgbm"], "params": "",
    }]))

    # 2. The keeper: same recipe, trained on every complete season, saved for predictions.
    final = make_lgbm(config["lgbm"], config["seed"]).fit(df[features], df[TARGET])
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    final.booster_.save_model(MODEL)
    print(f"\nsaved model trained on {seasons} ({len(df)} rows) to {MODEL}")


if __name__ == "__main__":
    main()
