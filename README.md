# FPL Assistant

Predicts every Fantasy Premier League player's points for the next three gameweeks, then picks your best XI, captain and transfers with an integer-programming optimiser.

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![CI](https://github.com/arjunn1510/fpl-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/arjunn1510/fpl-assistant/actions/workflows/ci.yml)

Demo video: [link coming soon]

## The problem
In FPL you manage a 15-player squad on a £100m budget and score points from real Premier League matches. Each week you choose a starting XI, a captain (double points) and up to a few transfers, where every extra transfer costs 4 points.

Predicting points is hard: managers rotate players without warning, fixtures vary in difficulty, a single goal swings a score from 2 to 8, and about 60% of player-fixture rows are players who did not play at all. The 2025-26 season also changed the scoring rules (defensive contribution points).

## How it works
```mermaid
flowchart LR
    A[vaastav archive<br/>2022-23 to 2026-27] --> C[Leak-free features<br/>rolling form, minutes, xG/xA,<br/>difficulty, price]
    B[Official FPL API<br/>live players and fixtures] --> C
    C --> D[LightGBM<br/>points per fixture]
    D --> E[Predictions<br/>next 3 gameweeks,<br/>x chance of playing]
    E --> F[Best XI + captain]
    E --> G[Transfer optimiser<br/>pulp + HiGHS]
    F --> H[FastAPI]
    G --> H
    H --> I[Next.js page]
```
The same feature code runs for training and for live predictions, so the two cannot drift apart.

## Data
- **History:** [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League), `merged_gw.csv` and `fixtures.csv` per season. Seasons 2022-23 to 2025-26 are complete (GW 1-38); 2026-27 is the live season. Older seasons are skipped because they have no xG/xA or `starts`.
- **Live:** the official FPL API (`bootstrap-static`, `fixtures`, per-player history), cached once per day.
- **Quirks handled:** older files are Latin-1 encoded; 2024-25 has 322 Assistant Manager rows that are not players; expected columns are checked on load so a renamed column fails loudly.

One row per player per fixture, 15 features, all computed from earlier gameweeks only:

| Feature | Meaning | Why it helps |
|---|---|---|
| `points_avg3`, `points_avg5` | Average points over the last 3 / 5 fixtures | Recent form |
| `minutes_avg3`, `minutes_avg5`, `minutes_last` | Recent minutes played | Is he a starter? The strongest signal: a player who doesn't play scores 0 |
| `starts_last3` | Starts in the last 3 fixtures | Regular starter vs rotation risk |
| `xg_avg3`, `xg_avg5`, `xa_avg3`, `xa_avg5` | Expected goals / assists over recent fixtures | Chance quality, less noisy than actual goals |
| `games_before` | Fixtures played so far this season | How much history the averages rest on |
| `difficulty` | FPL's 1-5 rating for this fixture | Easier opponents mean more goals and clean sheets |
| `was_home` | Home or away | Home teams score more |
| `price` | Current price | The market's view of player quality |
| `position` | GK / DEF / MID / FWD | Scoring rules differ by position |

## Model
**LightGBM** (gradient-boosted trees), trained on 2022-23 and 2023-24, chosen over Ridge regression in a time-based backtest. Trees handle missing history (a player's first game) and the categorical position natively, and pick up non-linear effects such as "0 minutes last game means likely 0 points". Settings live in [backend/configs/train.yaml](backend/configs/train.yaml), with a fixed seed.

The objective is the **mean** (`regression`, squared error), not the median. The median model has a lower MAE, but it under-predicts totals (its predicted total was 55-58% of the actual total on the validation folds, against 97% for the mean model). The optimiser adds predictions up across players and gameweeks, so totals need to be right.

## Evaluation
**Time-based backtest, never a random split.** Each fold trains on older seasons and validates on the next one, so the model never sees the future. A random split would let it train on GW20 and be tested on GW19.

| Fold | Train | Validate |
|---|---|---|
| 1 | 2022-23 | 2023-24 |
| 2 | 2022-23, 2023-24 | 2024-25 |
| Final test (looked at once) | 2022-23 to 2024-25 | 2025-26 |

The bar to beat is a simple baseline: each player's average points over their last 5 fixtures.
MAE = average points a prediction is off by (lower is better). Starter rank correlation = Spearman correlation per gameweek among players who played 60+ minutes, averaged (1 = perfect order, 0 = random); picking an XI and a captain is a ranking problem.

| Model | MAE fold 1 | MAE fold 2 | MAE 60+ min, fold 2 | Rank corr. fold 1 | Rank corr. fold 2 |
|---|---|---|---|---|---|
| Last-5 average (baseline) | 1.007 | 1.056 | 2.452 | 0.150 | 0.150 |
| Ridge | 1.025 | 1.036 | 2.226 | 0.195 | 0.208 |
| LightGBM, median objective | 0.804 | 0.848 | 2.244 | 0.206 | 0.215 |
| **LightGBM, mean objective (used)** | **0.960** | **0.992** | **2.206** | 0.175 | **0.231** |

![Backtest MAE by model](docs/figures/mae_by_model.png)

**Final test on 2025-26** (untouched until the model was chosen): MAE 0.966 vs 1.057 for last-5; players with 60+ minutes 2.369 vs 2.656; starter rank correlation 0.137 vs 0.054; calibration (predicted total / actual total) 0.93.

**Honest reading:**
- The model beats the baseline on every metric, but modestly: 5-6% lower overall MAE and 7-10% lower MAE on regular starters.
- Most of the median model's big MAE gain comes from players who did not play (MAE 0.13 vs 0.32): predicting near 0 for them is easy and makes the overall MAE look good. The 60+ minutes column is the one that matters for picking a team.
- The most important feature by far is `minutes_last` (about half of the total gain), then price and recent points. xG/xA add little on top.

**Does the advice actually win points?** `fpl.advisor.backtest` replays a whole season week by week with real points, FPL auto-substitutions and hits, starting from the same squad:

| Season | Advisor | Same optimiser, last-5 predictions | No transfers |
|---|---|---|---|
| 2024-25 | 2029 | 2029 | 1636 |
| 2023-24 | 2009 | 1960 | 1345 |

Making good transfers is worth 390 to 660 points a season. The model itself beats last-5 predictions by only 0 and 49 points, which is within luck. Requiring a hit to beat the no-hit option by 8 predicted points added 38 to 94 points a season in these replays.

Every training run is appended to `backend/artifacts/runs.csv` (model, fold, MAEs, rank correlation, settings).

## Transfer optimiser
An integer program solved with [pulp](https://coin-or.github.io/pulp/) and the HiGHS solver (about 4 s per run). For exactly 0, 1 and 2 transfers it finds the squad with the most predicted points over the next 3 gameweeks:

- **Variables:** binary per player: in the squad; starting in gameweek *n*; captain in gameweek *n*.
- **Objective:** sum of starters' predicted points, with the captain counted twice, over the 3 gameweeks.
- **Constraints:** 15 players (2 GK, 5 DEF, 5 MID, 3 FWD); a legal XI each gameweek (1 GK, at least 3 DEF, 2 MID, 1 FWD); one captain who starts; squad cost within squad value + bank; at most 3 players per club; exactly *n* players changed; ruled-out players are never bought.
- **Hits:** each transfer beyond the free ones costs 4 points. A hit must also beat the no-hit option by 8 predicted points, because the optimiser picks players whose predictions are more often too high than too low. Ties go to fewer transfers.
- **Free transfers** are estimated by replaying the team's history (wildcard and free hit weeks don't use any), and can be overridden.

The best XI for a single gameweek needs no solver: the best GK plus the top 3 DEF, 2 MID and 1 FWD must start, and the 4 remaining places go to the highest predicted outfielders.

## Tech stack
| Tool | Why |
|---|---|
| Python 3.12 + uv | Fast, locked, reproducible installs |
| pandas | Loading, cleaning and rolling features |
| LightGBM | Strong on tabular data, handles missing values and categories |
| scikit-learn | Ridge baseline model and preprocessing |
| pulp + HiGHS | Readable integer programming with a fast open-source solver |
| FastAPI + Pydantic | Typed, validated API with docs generated at `/docs` |
| Next.js + React + Tailwind | Web page with server-side calls to the API |
| pytest, ruff, GitHub Actions | Tests, lint and formatting, run on every push |

## Installation and usage
Requires [uv](https://docs.astral.sh/uv/) (and Node.js + pnpm for the web page). Commands run from `backend/`:
```bash
cd backend
uv sync                                      # install exact versions from uv.lock
uv run python -m fpl.data.fetch              # download and cache the data (into backend/data/)
uv run python -m fpl.training.baselines      # baseline MAE per fold
uv run python -m fpl.training.train          # Ridge + LightGBM vs baseline on the backtest folds
uv run python -m fpl.training.plots          # redraw docs/figures/mae_by_model.png
uv run python -m fpl.training.final          # final test once, then train on all seasons and save the model
uv run python -m fpl.inference.predict       # predict the next 3 gameweeks -> artifacts/predictions.csv
uv run python -m fpl.advisor.xi --team <id>                           # best XI, bench and captain
uv run python -m fpl.advisor.transfers --team <id> [--free-transfers N]   # best 0-2 transfers
uv run python -m fpl.advisor.backtest [--season 2024-25]              # replay a season (~15 min)
uv run uvicorn fpl.api.main:app --port 8000  # API; docs at http://127.0.0.1:8000/docs
```
Your team id is the number in the URL of your FPL points page. For the web page, in a second terminal: `cd frontend && pnpm install && pnpm dev`, then open http://localhost:3000.

API: `GET /predictions?gw=&position=&limit=&offset=` (paged, best first) and `GET /advice/{team_id}?free_transfers=`. Input is validated (422), an unknown team returns 404, the FPL API being down returns 502, and error messages are generic. CORS allows only `FPL_CORS_ORIGINS` (default `http://localhost:3000`).

## Project structure
```
backend/
  configs/train.yaml      seed, seasons, folds, hyperparameters, FPL rules
  src/fpl/
    data/                 download, cache, validate raw data
    features/             leak-free feature engineering
    training/             time-based split, baselines, training, metrics, run log, plots
    inference/            predictions for upcoming gameweeks from live data
    advisor/              best XI, transfer optimiser, season replay
    api/                  FastAPI app and response models
  tests/                  pytest, no network
frontend/                 Next.js page
docs/figures/             result plots
PLAN.md                   design decisions and experiment log
```

## Testing
```bash
cd backend
uv run pytest            # 55 tests, no network or data needed
uv run ruff check .      # lint
uv run ruff format --check .
```
Tests cover leakage (a fixture's features never use its own result or a later one, including double gameweeks), schema checks, the XI formation and captaincy, the optimiser (budget, max 3 per club, hit cost, ruled-out players), free-transfer estimation, double and blank gameweeks, auto-substitutions in the replay, and the API endpoints.

## Design decisions and challenges
- **Data leakage.** Every rolling feature is shifted by one fixture, so a row only sees results from before its own kickoff. A test checks this directly.
- **Double gameweeks.** You pick your team before both fixtures, so the second fixture must not see the first one's result. Both fixtures get the features from before the gameweek. In predictions, double gameweeks sum both fixtures and blank gameweeks score 0.
- **Frozen form for future gameweeks.** Predictions for GW+1 and GW+2 use form as of today; otherwise later fixtures would "see" earlier ones that have no results yet. The season replay freezes form the same way.
- **Mean vs median objective.** The median model wins on MAE but under-predicts totals by over 40%, which breaks an optimiser that sums predictions. Choosing by calibration rather than by MAE alone was the key modelling decision.
- **Negative results are kept.** Team and opponent strength features, carrying form across seasons and a separate minutes model were all tried and reverted because they did not beat the current model. They are recorded in [PLAN.md](PLAN.md).

## Limitations and future work
- The model's edge over a last-5 average is real but small; in the season replays most of the value comes from the optimiser, not the predictions.
- Form resets every season, so early-season predictions rest on little data.
- Selling price is taken as the current price; the real value needs an authenticated API call.
- Next round's chance of playing is applied to all 3 gameweeks, so an injured player stays at 0 even if back by GW+2.
- Fatigue ignores European and cup games.
- Next steps: predict minutes and points-per-minute separately with calibrated probabilities, add bookmaker odds as features, and plan chips (wildcard, bench boost).

## License
[MIT](LICENSE)
