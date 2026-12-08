"""Bar chart of validation MAE per model and fold, from the latest run in artifacts/runs.csv."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from fpl.data.fetch import BACKEND
from fpl.training.runlog import RUNS

OUT = BACKEND.parent / "docs" / "figures" / "mae_by_model.png"
MODELS = {
    "last-5 average": ("Last-5 average (baseline)", "#257de0"),
    "ridge": ("Ridge", "#f47230"),
    "lightgbm regression_l1": ("LightGBM, median objective", "#00b894"),
    "lightgbm regression": ("LightGBM, mean objective (used)", "#f2a600"),
}
PANELS = {"mae_overall": "All players", "mae_60plus": "Players with 60+ minutes"}


def latest_run(path: Path = RUNS) -> pd.DataFrame:
    runs = pd.read_csv(path)
    return runs[(runs["run_at"] == runs["run_at"].max()) & runs["model"].isin(MODELS)]


def plot(runs: pd.DataFrame, out: Path = OUT) -> None:
    folds = sorted(runs["valid_season"].unique())
    width = 0.8 / len(MODELS)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 4.6))
    for ax, (col, title) in zip(axes, PANELS.items(), strict=True):
        for k, (model, (label, color)) in enumerate(MODELS.items()):
            vals = runs[runs["model"] == model].set_index("valid_season").loc[folds, col]
            xs = [f + (k - 1.5) * width for f in range(len(folds))]
            bars = ax.bar(xs, vals, width * 0.92, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2, color="#333333")
        ax.set_xticks(range(len(folds)), [f"validate {s}" for s in folds])
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_ylabel("MAE (points, lower is better)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=len(MODELS))
    fig.suptitle("Time-based backtest: model vs last-5 baseline", fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    plot(latest_run())
    print(f"saved {OUT}")
