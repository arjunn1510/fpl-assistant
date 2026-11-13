# FPL Assistant plan

## Goal
A web app. You enter your FPL team ID and it tells you:
- **Next gameweek:** best XI, bench order, captain and vice-captain, and who to replace if injured or tired.
- **Transfers:** whether to make one, judged over the **next 3 gameweeks**, with a plain-English reason for each suggestion.

**Learning style:** each step is built, explained (what and why), and shown with its commands and output before moving on.

## Project rules
- Python 3.12 with **uv** (`uv.lock` committed). **pnpm** for the web page.
- Settings live in `configs/*.yaml`. Seeds are fixed.
- **`README.md`** is updated after every new feature or change: what the project does, how to run it, current results, known limits.
- **`PLAN.md`** (this file) is kept up to date as decisions change.
- Git is local only, with a commit per working step. No pushing. `backend/data/` and `backend/artifacts/` are never committed.
- Dev servers are run by the user only.
- Every step shows the command and its output.

## Repo layout
```
backend/                 Python 3.12 + uv
  configs/               settings (seed, seasons, hyperparameters)
  src/fpl/data/          step 1: download, cache, validate
  src/fpl/features/      step 2: model inputs from past fixtures only
  src/fpl/training/      steps 3-6: split, baselines, train, evaluate, run log
  src/fpl/inference/     step 7: predict next gameweeks
  src/fpl/advisor/       steps 8-9: best XI, captain, transfers
  src/fpl/api/           step 10: FastAPI
  tests/  notebooks/
  data/  artifacts/      gitignored: raw data, trained models, run log
frontend/                step 11: Next.js page
```

## Tools
| Tool | Used for |
|---|---|
| requests | Downloads, with timeouts and caching |
| pandas / numpy | Loading, cleaning, features (most of the work) |
| scikit-learn | Ridge and MAE |
| lightgbm | Main model |
| pulp | Optimizer for XI and transfers |
| pyyaml | Config |
| pytest | Tests |
| FastAPI, Next.js | The app |

## Prediction target
**FPL points scored in one fixture.** Each row is one player in one fixture; `merged_gw.csv` is already shaped this way.
- Double gameweek: add up both fixtures.
- Blank gameweek: 0.

## Data
- **History:** vaastav/Fantasy-Premier-League `data/<season>/gws/merged_gw.csv`. Season folders exist for 2016-17 to 2026-27. Weekly updates stopped after 2024-25 and were replaced by three major updates per season.
- **Live data:** official FPL API (no key), with timeouts and caching to `backend/data/raw/`:
  - `bootstrap-static/`: players, prices, `status`, `chance_of_playing_next_round`, `news`
  - `element-summary/{id}/`: this season's per-gameweek history
  - `fixtures/`: opponents and difficulty
  - `entry/{team_id}/event/{gw}/picks/` and `entry/{team_id}/history/`: your squad, bank, transfer history
- **Step 1 checks:**
  - which seasons are complete
  - which seasons have xG
  - **schema validation:** it fails clearly if required columns are missing
- **Split (confirmed in step 1: 2022-23 to 2025-26 are complete, GW 1-38):**
  - Train 2022-23 + 2023-24, validate 2024-25, final test 2025-26.
  - Seasons before 2022-23 are not used: they have no xG/xA or `starts`.
  - The final test season is used **once**, at the end.
- **Step 1 findings:**
  - 2024-25 has 322 Assistant Manager ("AM") rows: drop in step 2.
  - 2025-26 added defensive-contribution points, so scoring rules changed. That makes it a realistic test season.
  - `xP` (FPL's own expected points) exists but is **not** used as a feature: its timing is unclear, so it could leak.
- **Step 2 decisions:**
  - Double-gameweek fixtures share the features from before the gameweek. A test covers this, including a double gameweek as a player's first.
  - Form resets each season (per-season `element` id). Upgrade later with a stable cross-season id.
- **Steps 3-4 findings:**
  - Backtest folds live in `configs/train.yaml` (`split.folds`).
  - The last-5 average is the best baseline: MAE 1.007 and 1.056.
  - 60% of rows have 0 minutes, which makes overall MAE flattering. Judge models on the overall number **and** the 60+ minutes band, where last-5 is 2.452, barely better than a constant.
- **Step 5 findings:**
  - LightGBM beats last-5 in both folds: 0.804 vs 1.007 and 0.848 vs 1.056. No overfitting.
  - For starters (60+ minutes) the gain is small: 2.24 vs 2.45. Ridge matches LightGBM there.
  - Objective question for step 6: `regression_l1` (MAE) pulls predictions toward the median. The advisor sums expected points, which is a **mean**. Compare with `regression` (squared error) on MAE **and** on how well it ranks starters.
  - The model is not saved yet. Step 7 retrains on all complete seasons and saves to `artifacts/`.
  - `difficulty` comes from the archive's end-of-season fixtures file. FPL sometimes revises these ratings mid-season, so there's a small possible leak. Accepted for now.
- **Step 6 findings:**
  - Run log: `training/runlog.py` appends one row per (model, fold) to `artifacts/runs.csv`.
  - New metric: starter rank correlation (Spearman per gameweek, 60+ min players, averaged).
  - Objective comparison was mixed: `regression_l1` ranks starters better in fold 23-24 (0.206 vs 0.175),
    `regression` in fold 24-25 (0.231 vs 0.215). Keep `regression_l1`. All models still rank starters weakly (~0.2).
  - Open for step 7: L1 predicts the median, which undervalues players who sometimes haul. Check whether
    summed predictions are too low (calibration), and revisit if they are.
- **Step 7 decisions:**
  - Objective switched to `regression` (mean). The validation folds showed L1 totals were only ~55% of real points,
    which would make every "+X points vs a -4 hit" comparison wrong. The L1 final test was run first (calibration 0.50)
    and prompted the check, but the decision was made on validation folds, not the test season.
  - Final test, 2025-26: MAE 0.966 (last-5 1.057), 60+ min 2.369 (2.656), rank corr 0.137 (0.054), calibration 0.93.
  - Keeper model: trained on 2022-23 to 2025-26, saved to `artifacts/model.txt`.
  - Live history comes from `element-summary/{id}` (~670 requests, cached per day, ~3.5 min on the first run).
  - Form is frozen at the next fixture for all 3 gameweeks; only the fixture details (home/away, difficulty) change.
  - Availability = `chance_of_playing_next_round`; empty means 1 if status is "a", else 0. Applied to all 3 gameweeks.
  - Expected minutes = minutes over the last 3 games x availability (a simple proxy, not a model).
- **Step 8 decisions:**
  - No `pulp` for the XI: forcing the top 3 DEF / 2 MID / 1 FWD and filling 4 places by points is provably optimal.
    `pulp` is kept for step 9, where transfers make the search genuinely hard.
  - Squad = the team's picks for the *current* gameweek, so transfers made for the next one show up only after the deadline.
- **Step 9 decisions:**
  - `pulp[highs]` added. pulp 4 no longer bundles the CBC solver, so the HiGHS extra (`highspy`) provides one.
    pulp 4 also changed its API: variables come from `prob.add_variable_dict`, and `solve()` returns a stats object.
  - Each option forces *exactly* n transfers, so "1 transfer" can be impossible (e.g. nothing affordable): it is then skipped.
  - The score counts XI points only (bench = 0), so the solver happily buys the cheapest bench players.
  - Free-transfer estimate: 1 per gameweek, rolls over to 5, wildcard/free hit weeks free. One-off FPL gifts are not known.
- **Step 10 decisions:**
  - `advisor/team.py` holds the "read a team from FPL" code, shared by both CLIs and the API.
  - New dependencies: `fastapi` (the API), `uvicorn` (the server that runs it), and `httpx2` for tests (dev only).
  - Endpoints are plain `def`, so FastAPI runs them in worker threads and the 4 s solver doesn't block other requests.
  - The concurrency cap is per process (in memory). Move it to Redis per client if this is ever deployed.
  - The API reads `predictions.csv` and doesn't refresh it: run `fpl.inference.predict` daily.
- **Step 11 decisions:**
  - One Server Component page: Next.js calls the API on its server, so the browser never talks to the API and
    no client-side fetching library is needed. The API's CORS setting is now only for direct browser use.
  - The form is `next/form`, so the team ID and free-transfer override live in the URL (`/?team=&ft=`).
  - Cache Components is on (Next 16 default), so the URL-reading part sits inside `<Suspense>`; the header is static.
  - No shadcn or form libraries: one input and one select don't need them. Add them if the page grows.
  - The API returns club ids, not names, so the page shows no club column.
- **Step 12 finding (reverted):**
  - Tried own-team and opponent strength: average xG created and conceded over the last 5 matches
    (a side's xG = the sum of its players' xG), leak-free and double-gameweek safe.
  - Worse in both folds for `lightgbm regression`: MAE 0.960 -> 0.971 and 0.992 -> 0.994, 60+ min 2.318 -> 2.328 and
    2.206 -> 2.208, rank corr 0.175 -> 0.176 and 0.231 -> 0.226. Train MAE fell, so the extra columns were overfitting.
  - `price` and `difficulty` already carry team quality and opponent strength. Code reverted; the runs stay in `runs.csv`.
- **Step 13b findings (advice backtest, `advisor/backtest.py`):**
  - Replays a validation season: model trained on earlier seasons only, form frozen per decision like live use,
    real points with auto-subs (formation kept legal; vice doubled if the captain doesn't play), hits deducted.
  - 2024-25, same GW1 squad for all: advisor 2029 net (2169 - 140 hits), last-5 average with the same optimiser 2029,
    advisor capped at 1 transfer (no hits) 1942, no transfers 1636.
  - 2023-24 (model trained on 2022-23 only): advisor 2009 (2153 - 144), last-5 1960, no transfers 1345.
    The model is ahead of last-5 by 0 and +49: slightly better, within luck. 2 transfers in 35-36 of 37 weeks both seasons.
  - At GW1 form is empty (it resets each season), so the start squad goes mostly by price; in 2023-24 it even picked
    Kane, who had left for Bayern (the archive still lists him at GW1; live data marks such players unavailable).
  - Transfers are worth ~+390 a season, and the hits paid off (+87 vs no hits). But the model's decisions are no better
    than last-5's: improving rank correlation is what would turn into points.
  - Limits: one season, no chips, no injury news in the archive (auto-subs only), selling price = current price.
- **Step 13a finding (reverted):**
  - Tried tracking players by FPL's permanent `code` (from the archive's `players_raw.csv`), so rolling form carries
    over the summer instead of resetting each season. Leak tests passed.
  - Whole season, `lightgbm regression`: no gain (MAE 0.960 -> 0.965 and 0.992 -> 0.992; rank corr 0.175 -> 0.170 and
    0.231 -> 0.226).
  - The target was the early weeks, and they got WORSE: GW1-6 starter rank corr 0.253 -> 0.222 (2023-24) and
    0.302 -> 0.256 (2024-25). GW7-38 is unchanged.
  - Why: with no form, the model leans on pre-season price, which already prices in summer transfers and new roles.
    Last May's form is stale. Possible follow-up: last-season totals as *separate* features, keeping in-season form reset.
- **Step 14 finding (reverted): minutes model**
  - Tried 3 LightGBM models: a classifier for 0 / 1-59 / 60+ minutes, plus points-if-playing regressors per band,
    combined as P(band) x points. New playing-time inputs: starts, sub appearances, early subs (last 5), fixtures
    since last start, rest days.
  - Tie with today's model. MAE / 60+ / rank corr, 2023-24: 0.960/2.318/0.175 today, 0.959/2.314/0.172 with the new
    inputs only, 0.957/2.320/0.179 three models. 2024-25: 0.992/2.206/0.231, 0.991/2.200/0.232, 0.994/2.212/0.233.
  - The classifier itself is good (log loss 0.49-0.51 vs 0.91-0.95 for average odds), but today's model already
    learns playing time from `minutes_last` / `starts_last3`. What's missing is news (injuries, rotation), not shape.
  - Three tries (steps 12, 13a, 14) all tie: the model is at the limit of the archive's information. Next gains need
    new information (the daily FPL snapshots now being saved hold injury news) or better decisions.
- **Step 15 decision: hit margin = 8**
  - A transfer option that costs a hit must beat the best no-hit option by `transfers.hit_margin` predicted points.
    Reason: the optimiser picks the players whose predictions look best, and those are more often too high than too
    low (the "optimiser's curse"), so a small predicted gain after a hit is often a real loss.
  - Advisor replays, net points by margin 0 / 2 / 4 / 8: 2023-24 2009 / 1952 / 2067 / 2047, 2024-25 2029 / 2062 / 2008 / 2073.
    Only 8 won both. Confirmed once on 2025-26 (model trained on 2022-25): margin 0 2057, margin 8 2151 (+94).
  - With 8, hits drop from ~35 weeks a season to 3-10. Reported "net" points stay the real ones; the margin only
    affects which option is recommended.
- **Rolling backtest:**
  - Train up to season N, validate on N+1, then repeat one season later.
  - A model counts as better only if it wins in every round.

## How training works (the pipeline)
1. **Load:** pandas reads each season and stacks them. Each row is one player in one fixture.
2. **Clean:**
   - consistent column names
   - a stable player ID across seasons
   - price in £m
   - sort by player, season, gameweek and kickoff time
3. **Features:** `groupby(player)` + `shift(1)` + `rolling(3/5).mean()`, so a fixture only sees earlier fixtures. `shift(1)` is what prevents leakage.
4. **X and y:** X is the feature columns, y is the points in that fixture.
5. **Split** by season.
6. **Baselines:** global mean and last-5 average.
7. **Train:** `fit`, then `predict`, then MAE. Same pattern for every model.
8. **Inspect:**
   - overall MAE, plus MAE by position and by minutes band (0, 1–59, 60+)
   - feature importance
   - training vs validation MAE, to check for overfitting
   - save the model and log the run to `backend/artifacts/runs.csv`
9. **Predict:** the same feature code on live data, adjusted for chance of playing.

## Models (each must beat the last in the backtest)
1. Global-mean baseline
2. Last-5-average baseline (the bar to beat)
3. Ridge linear regression
4. One LightGBM with position as a feature
5. Per-position models, only if the backtest shows a clear gain

## Steps (stop and show results after each)

### Phase A: Predictor
- **Step 0, setup:**
  - git, uv, packages
  - `backend/` and `frontend/` folders, one backend package per pipeline stage
  - `.gitignore`, `configs/train.yaml`
  - README.md (root, backend, frontend) and PLAN.md
- **Step 1, `data/fetch.py`:** download and cache, row counts, season check, schema validation.
- **Step 2, `features/build.py`:**
  - rolling points, minutes and xG/xA (3 and 5); home/away; fixture difficulty; price; position
  - fatigue proxies (minutes last game, starts in last 3)
  - a leakage test
- **Step 3:** time-based split and rolling backtest.
- **Step 4:** baselines.
- **Step 5, `training/train.py`:** Ridge, then LightGBM. Results table: overall MAE plus MAE by position and by minutes band, then feature importance.
- **Step 6:** run log in `backend/artifacts/runs.csv`.

### Phase B: Predictions
- **Step 7, `inference/predict.py`:** points per fixture for the next 3 gameweeks.
  - Availability is a probability: multiply by chance of playing.
  - Hard zero only for players definitely out (injured, suspended or unavailable status with 0% chance).
  - Output, per player: predicted points, expected minutes, fixture count, availability, and a "limited data" flag for players with few recent games.

### Phase C: Advisor
- **Step 8, best XI:**
  - formation rules (1 GK, ≥3 DEF, ≥2 MID, ≥1 FWD), bench order
  - captain and vice-captain from available starters, next gameweek
- **Step 9, transfers:**
  - **Explicit inputs:** squad, bank, free transfers (estimated, with override), hit cost.
  - Search 0 to 2 transfers, max 3 players per club, within budget.
  - Score = predicted points over the next 3 gameweeks, minus hits.
  - *Limit:* form is frozen at today's value, and only the fixtures change.
  - **Explanations**, for example: "A → B: +4.2 pts over 3 GWs after the −4 hit; 2 home games; 95% chance of playing."

### Phase D: App
- **Step 10, FastAPI (`backend/src/fpl/api/`):**
  - `/predictions` and `/advice/{team_id}`
  - validated input, timeouts, generic errors
- **Step 11, Next.js page (`frontend/`):**
  - XI, captain, bench, transfers with reasons
  - expected minutes, fixture count and "limited data" labels

## Known limits
- Selling price is approximated by the current price, because the real value needs login.
- Free transfers are estimated, and you can override them.
- Fatigue ignores European and cup games.
- Availability isn't calibrated yet. The archive has no past injury statuses, so calibration waits until we've collected live data ourselves.
- The 3-gameweek transfer score freezes form.
- Next round's chance of playing is applied to all 3 gameweeks, so injured players are 0 even if back in GW+2.

## Tests
- **Leakage:** a fixture's features never use its own result.
- **Schema:** missing columns fail clearly.
- **XI:** valid formation; captain and vice-captain are different available starters.
- **Transfers:** budget respected, max 3 per club, hit cost applied, unavailable players never brought in.
- **Double and blank gameweeks:** points summed, or 0.
- **API:** both endpoints, including an invalid team ID.
