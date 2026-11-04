# FPL Assistant

Predicts each Fantasy Premier League player's points for upcoming fixtures, then (later) recommends your best XI, captain and transfers. Built step by step as an ML learning project. See [PLAN.md](PLAN.md) for the full plan.

## Repo layout
```
backend/    Python: data, features, model training, predictions, advisor, API  → backend/README.md
frontend/   Next.js web page (step 11)                                       → frontend/README.md
PLAN.md     The full plan and decisions
```

## Status
| Step | What | Status |
|---|---|---|
| 0 | Project setup | ✅ done |
| 1 | Fetch and cache data | ✅ done |
| 2 | Features | ✅ done |
| 3–4 | Time-based split + baselines | ✅ done |
| 5 | Ridge + LightGBM | ✅ done |
| 6 | Run log + objective comparison | ✅ done |
| 7 | Next-gameweek predictions | ⏳ next |
| 8–9 | Best XI and transfer advisor | — |
| 10–11 | FastAPI + web page | — |

## Quick start
Requires [uv](https://docs.astral.sh/uv/).
```bash
cd backend
uv sync          # install exact versions from uv.lock
uv run pytest    # run tests
uv run python -m fpl.data.fetch       # step 1: download + cache data, check columns
uv run python -m fpl.features.build   # step 2: build features, print a summary
uv run python -m fpl.training.baselines   # steps 3-4: backtest folds + baseline MAE
uv run python -m fpl.training.train       # steps 5-6: Ridge + LightGBM vs last-5, logs to artifacts/runs.csv
```

## Features (step 2)
One row per player per fixture, 15 features, all computed from **earlier gameweeks only**:
- Rolling averages over the last 3 and 5 fixtures: points, minutes, xG, xA
- `minutes_last`, `starts_last3` (regular starter? tired?), `games_before` (how much history)
- `difficulty` (FPL's 1–5 rating for this fixture), `was_home`, `price`, `position`

Double gameweeks: both fixtures get the features from before the gameweek, because you pick your team before either game.
Form resets each season for now (players are matched by a per-season id).

## Data
- **History:** [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League), `merged_gw.csv` + `fixtures.csv` per season.
- **Seasons used:** 2022-23, 2023-24 (train), 2024-25 (validate), 2025-26 (final test), 2026-27 (live, GW 1–6 in the archive).
  Older seasons are skipped: no xG/xA or `starts` before 2022-23.
- **Live:** official FPL API (`bootstrap-static`, `fixtures`), cached once per day.
- **Quirks found:** pre-2019 files are Latin-1 encoded; 2024-25 has 322 Assistant Manager ("AM") rows to drop;
  2025-26 introduced defensive-contribution points (scoring rules changed).

## Results
MAE = average points a prediction is off by (lower is better). Rolling backtest, two folds:

| Model | train 22-23 → valid 23-24 | train 22-24 → valid 24-25 | valid 24-25, players with 60+ min |
|---|---|---|---|
| Global mean | 1.478 | 1.436 | 2.483 |
| Global median | 1.068 | 1.159 | 3.440 |
| Last-5 average (bar to beat) | 1.007 | 1.056 | 2.452 |
| Ridge | 1.025 | 1.036 | 2.226 |
| **LightGBM** | **0.804** | **0.848** | 2.244 |

- LightGBM beats last-5 in both folds (about 20% lower MAE). No overfitting: train MAE 0.83 vs validation 0.80–0.85.
- Most of the gain is on players who didn't play (0.13 vs 0.32). For 60+ minute starters the gain is about 9%, and Ridge is just as good there.
- **Objective (step 6):** LightGBM trained to predict the median (`regression_l1`) vs the mean (`regression`).
  Starter rank correlation (Spearman per gameweek, 60+ min players; 1 = perfect order, 0 = random):

  | | fold 23-24 | fold 24-25 |
  |---|---|---|
  | last-5 average | 0.150 | 0.150 |
  | Ridge | 0.195 | 0.208 |
  | LightGBM `regression_l1` | **0.206** | 0.215 |
  | LightGBM `regression` | 0.175 | **0.231** |

  Mixed (each wins one fold), so by the "must win every fold" rule we keep `regression_l1`. `regression` is much worse
  on overall MAE (0.96 / 0.99) because it spreads small expected points onto players who then don't play.
- Every run is appended to `backend/artifacts/runs.csv` (model, fold, MAEs, rank correlation, settings).
- Top LightGBM features: position, minutes last game, price, recent minutes, points over 5. xG/xA add little on top of these.

60% of rows are players who didn't play (0 points), which makes overall MAE look small.
The 60+ minutes column is the one that matters for picking a team.

## Known limits
See "Known limits" in [PLAN.md](PLAN.md).
