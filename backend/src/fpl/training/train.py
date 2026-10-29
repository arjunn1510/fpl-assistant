"""Step 5: train Ridge and LightGBM on each backtest fold and compare them with the best baseline.

Run from backend/:  uv run python -m fpl.training.train
"""

import lightgbm as lgb
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fpl.data.fetch import CONFIG
from fpl.features.build import TARGET, build_features, feature_columns, load_history
from fpl.training.evaluate import mae_breakdown
from fpl.training.split import folds


def make_ridge(features: list[str], alpha: float):
    """Linear model. Needs numbers only, with no gaps and similar scales, so we prepare the data first."""
    numeric = [f for f in features if f != "position"]
    prep = ColumnTransformer([
        # Missing history -> the training average; then rescale so every feature has a similar range.
        ("num", make_pipeline(SimpleImputer(strategy="mean"), StandardScaler()), numeric),
        # "MID" -> [0, 0, 1, 0]: one yes/no column per position.
        ("pos", OneHotEncoder(handle_unknown="ignore"), ["position"]),
    ])
    return make_pipeline(prep, Ridge(alpha=alpha))


def make_lgbm(params: dict, seed: int) -> lgb.LGBMRegressor:
    """Boosted trees handle gaps and categories (like position) natively, so no preparation needed."""
    return lgb.LGBMRegressor(**params, random_state=seed, verbose=-1)


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    features = feature_columns(config["rolling_windows"])
    df = build_features(load_history(config["history_seasons"]), config["rolling_windows"])

    for valid_season, train, valid in folds(df, config["split"]):
        X_train, y_train, X_valid = train[features], train[TARGET], valid[features]
        models = {
            "ridge": make_ridge(features, config["ridge"]["alpha"]),
            "lightgbm": make_lgbm(config["lgbm"], config["seed"]),
        }
        preds = {"last-5 average": valid["points_avg5"].fillna(y_train.mean())}
        train_mae = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            preds[name] = pd.Series(model.predict(X_valid), index=valid.index)
            train_mae[name] = (y_train - model.predict(X_train)).abs().mean()

        print(f"\n=== train {sorted(train['season'].unique())} -> validate {valid_season} ===")
        print(pd.DataFrame({name: mae_breakdown(valid, p, TARGET) for name, p in preds.items()}).to_string())
        # A big gap between training and validation error means the model memorised instead of learned.
        print("train MAE: " + ", ".join(f"{n} {m:.3f}" for n, m in train_mae.items()))

    # Which features LightGBM leaned on most (last fold). "gain" = how much each one reduced the error.
    booster = models["lightgbm"].booster_
    importance = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
    print("\nLightGBM feature importance (share of total gain):")
    print((importance / importance.sum()).sort_values(ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
