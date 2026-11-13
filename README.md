# FPL Assistant

Predicts each Fantasy Premier League player's points for upcoming fixtures, then recommends your best XI, captain and transfers. Built step by step as an ML learning project. See [PLAN.md](PLAN.md) for the full plan.

## Repo layout
```
backend/    Python: data, features, model training, predictions, advisor, API  → backend/README.md
frontend/   Next.js web page                                                 → frontend/README.md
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
| 7 | Final test + next-3-gameweek predictions | ✅ done |
| 8 | Best XI, bench, captain | ✅ done |
| 9 | Transfer advisor | ✅ done |
| 10 | FastAPI | ✅ done |
| 11 | Web page | ✅ done |
| 12 | Team/opponent strength features | ❌ tried, no gain, reverted |
| 13a | Form carried across seasons | ❌ tried, worse early season, reverted |
| 13b | Advice backtest (replay a season) | ✅ done |
| 14 | Minutes model (3 LightGBM models) | ❌ tried, tie, reverted |
| 15 | Hit rule: a hit must win by 8+ points | ✅ done, +38 / +44 / +94 a season |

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
uv run python -m fpl.training.final       # step 7: final test once, train on all seasons, save model
uv run python -m fpl.inference.predict     # step 7: predict next 3 GWs -> artifacts/predictions.csv
uv run python -m fpl.advisor.xi --team <id>   # step 8: best XI, bench order, captain for next GW
uv run python -m fpl.advisor.transfers --team <id> [--free-transfers N]   # step 9: best 0-2 transfers
uv run uvicorn fpl.api.main:app --port 8000   # step 10: API (you start it); docs at http://127.0.0.1:8000/docs
uv run python -m fpl.advisor.backtest [--season 2024-25]   # step 13b: replay a season following the advice (~15 min)
```
Then the web page (step 11), in a second terminal: `cd frontend && pnpm install && pnpm dev`, open http://localhost:3000.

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

  Mixed (each wins one fold). **Step 7 decided it with calibration** (predicted total / actual total, validation folds):
  `regression_l1` 0.58 / 0.55, `regression` 0.97 / 0.97. The advisor adds predictions up, so we use `regression`.
- **Final test (step 7, 2025-26, looked at once):** LightGBM `regression` vs last-5: MAE 0.966 vs 1.057;
  60+ min players 2.369 vs 2.656; starter rank correlation 0.137 vs 0.054; calibration 0.93.
  2025-26 changed the scoring rules (defensive contributions), so it is harder than the validation seasons.
- **Predictions (step 7):** `artifacts/predictions.csv`, one row per player per gameweek: predicted points
  (x chance of playing, doubles summed, blanks 0), expected minutes, fixture count, availability, `limited_data`.
- **Best XI (step 8):** your team id is the number in the URL of your FPL points page. Starts the best GK, the
  top 3 DEF / 2 MID / 1 FWD, then the 4 best remaining outfielders (exact, no optimiser needed). Bench: spare GK,
  then outfielders best first. Captain and vice: the two best starters who are not ruled out.
- **Transfers (step 9):** integer programming with `pulp` + the HiGHS solver. For exactly 0, 1 and 2 transfers it
  finds the squad with the most predicted XI points (best XI and captain each gameweek) over the next 3 gameweeks,
  within budget (squad value + bank), max 3 per club, never buying a ruled-out player. Then it subtracts hits
  (-4 per transfer beyond the free ones) and recommends the best; ties go to fewer transfers.
  An option that takes a hit must win by at least 8 predicted points (`transfers.hit_margin`, step 15). About 4 s per run.
  Free transfers are estimated from your history (wildcard/free hit weeks don't use any); override with `--free-transfers`.
- **API (step 10):** `GET /predictions?gw=&position=&limit=&offset=` (paged, best first) and
  `GET /advice/{team_id}?free_transfers=` (best XI + captain for the next GW, transfer options and reasons).
  Input is validated (bad values get 422), an unknown team gets 404, FPL being down gets 502, and errors are generic.
  CORS allows only `FPL_CORS_ORIGINS` (default `http://localhost:3000`). At most 2 advice requests run at once (else 429).
- **Web page (step 11):** enter a team ID, see the best XI with C/VC, the bench, transfer options and reasons.
  See [frontend/README.md](frontend/README.md).
- **Advice backtest (step 13b):** replays 2024-25 week by week with real points, auto-subs and hits:
  advisor 2029 net, last-5 with the same optimiser 2029, advisor max 1 transfer 1942, no transfers 1636.
  2023-24: advisor 2009, last-5 1960, no transfers 1345. Transfers matter a lot (+390 to +660 a season);
  the model beats last-5 only slightly (0 and +49), within luck.
- Every run is appended to `backend/artifacts/runs.csv` (model, fold, MAEs, rank correlation, settings).
- Top LightGBM features: position, minutes last game, price, recent minutes, points over 5. xG/xA add little on top of these.

60% of rows are players who didn't play (0 points), which makes overall MAE look small.
The 60+ minutes column is the one that matters for picking a team.

## Known limits
See "Known limits" in [PLAN.md](PLAN.md).
