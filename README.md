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
| 1 | Fetch and cache data | ⏳ next |
| 2–6 | Features, split, baselines, models, run log | — |
| 7 | Next-gameweek predictions | — |
| 8–9 | Best XI and transfer advisor | — |
| 10–11 | FastAPI + web page | — |

## Quick start
Requires [uv](https://docs.astral.sh/uv/).
```bash
cd backend
uv sync          # install exact versions from uv.lock
uv run pytest    # run tests
```

## Results
None yet.

## Known limits
See "Known limits" in [PLAN.md](PLAN.md).
