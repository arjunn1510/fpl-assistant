# FPL Assistant

Predicts each Fantasy Premier League player's points for upcoming fixtures, then (later) recommends your best XI, captain and transfers. Built step by step as an ML learning project. See [PLAN.md](PLAN.md) for the full plan.

## Status
| Step | What | Status |
|---|---|---|
| 0 | Project setup | ✅ done |
| 1 | Fetch and cache data | ⏳ next |
| 2–6 | Features, split, baselines, models, run log | — |
| 7 | Next-gameweek predictions | — |
| 8–9 | Best XI and transfer advisor | — |
| 10–11 | FastAPI + web page | — |

## Setup
Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # create .venv and install exact versions from uv.lock
uv run pytest    # run tests
```

## Layout
```
configs/      training settings (seed, seasons, model hyperparameters)
src/fpl/      project code
tests/        pytest tests
notebooks/    exploration only, never imported by src/
data/         downloaded data (gitignored)
models/       trained models (gitignored)
```

## Results
None yet.

## Known limits
See "Known limits" in [PLAN.md](PLAN.md).
