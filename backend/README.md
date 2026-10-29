# Backend

Python 3.12 + uv. Holds the whole ML pipeline and the API.

## How data flows
```
 data/ ──► features/ ──► training/ ──► artifacts/model
 (raw)     (model inputs)  (fit + evaluate)     │
                                                ▼
 live API ──► features/ ──► inference/ ──► advisor/ ──► api/ ──► frontend
                            (predicted pts)  (XI, transfers)
```
The same `features/` code is used for training and for live predictions, so they can never drift apart.

## Layout
| Path | What lives there | Step |
|---|---|---|
| `configs/` | Settings: seed, seasons, model hyperparameters | all |
| `src/fpl/data/` | Download, cache and validate raw data | 1 |
| `src/fpl/features/` | Build model inputs from past fixtures only | 2 |
| `src/fpl/training/` | Split, baselines, training, evaluation, run log | 3–6 |
| `src/fpl/inference/` | Predict next gameweeks with the saved model | 7 |
| `src/fpl/advisor/` | Best XI, captain, transfer suggestions | 8–9 |
| `src/fpl/api/` | FastAPI endpoints for the frontend | 10 |
| `tests/` | pytest tests | all |
| `notebooks/` | Exploration only; never imported by `src/` | — |
| `data/` | Downloaded data (gitignored) | — |
| `artifacts/` | Trained models and run log (gitignored) | — |

## Commands
Run from this `backend/` folder:
```bash
uv sync          # install exact versions from uv.lock
uv run pytest    # run tests
```
