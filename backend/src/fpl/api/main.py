"""Step 10: the HTTP API the web page talks to.

Run from backend/ (you start it yourself):  uv run uvicorn fpl.api.main:app --port 8000
Docs: http://127.0.0.1:8000/docs
Needs artifacts/predictions.csv (refresh with `uv run python -m fpl.inference.predict`).
"""

import logging
import os
import threading
from typing import Annotated

import pandas as pd
import requests
import yaml
from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware

from fpl.advisor.team import SeasonNotStarted, TeamNotFound, load_team
from fpl.advisor.transfers import estimate_free_transfers, explain, recommend, wide
from fpl.advisor.xi import best_xi, next_gw_squad
from fpl.api.schemas import Advice, PredictionPage, Position, SquadPlayer
from fpl.data.fetch import CONFIG
from fpl.inference.predict import PREDICTIONS

log = logging.getLogger("fpl.api")
SETTINGS = yaml.safe_load(CONFIG.read_text())["transfers"]
MAX_TEAM_ID = 100_000_000  # FPL ids are ~12 million today; anything far above is junk input

app = FastAPI(title="FPL Assistant", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    # Explicit origins only. Default: the Next.js dev server.
    allow_origins=os.environ.get("FPL_CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["GET"],
    allow_headers=[],
)

# /advice runs an optimiser for a few seconds and calls the FPL API, so cap how many run at once.
# shortcut: per-process limit, fine for one local server; upgrade to a Redis rate limiter per client when deployed.
ADVICE_SLOTS = threading.BoundedSemaphore(2)


def load_predictions() -> pd.DataFrame:
    if not PREDICTIONS.exists():
        log.error("missing %s: run fpl.inference.predict", PREDICTIONS)
        raise HTTPException(503, "Predictions are not ready yet. Try again later.")
    # Read news as text even when every cell is empty (pandas would otherwise guess a number column).
    return pd.read_csv(PREDICTIONS, dtype={"news": "string"}).assign(news=lambda d: d["news"].fillna(""))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/predictions", response_model=PredictionPage)
def predictions(
    gw: Annotated[int | None, Query(ge=1, le=38, description="gameweek; default: the next one")] = None,
    position: Position | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=10_000)] = 0,
) -> PredictionPage:
    """Predicted points per player for one gameweek, best first."""
    df = load_predictions()
    df = df[df["GW"] == (gw if gw is not None else df["GW"].min())]
    if position is not None:
        df = df[df["position"] == position]
    df = df.sort_values(["pred_points", "element"], ascending=[False, True])
    page = df.iloc[offset: offset + limit]
    return PredictionPage(total=len(df), limit=limit, offset=offset, items=page.to_dict("records"))


# Plain `def`, not `async def`: FastAPI runs it in a worker thread, so the slow solver and FPL calls
# don't block other requests.
@app.get("/advice/{team_id}", response_model=Advice)
def advice(
    team_id: Annotated[int, Path(ge=1, le=MAX_TEAM_ID, description="your FPL team id")],
    free_transfers: Annotated[int | None, Query(ge=0, le=SETTINGS["max_free"], description="override the estimate")] = None,
) -> Advice:
    """Best XI, captain and bench for the next gameweek, and the best 0-2 transfers over the next gameweeks."""
    if not ADVICE_SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Busy right now. Try again in a few seconds.")
    try:
        preds = load_predictions()
        try:
            team = load_team(team_id)
        except TeamNotFound:
            raise HTTPException(404, "Team not found.")
        except SeasonNotStarted:
            raise HTTPException(503, "The season has not started yet.")
        except requests.RequestException:
            log.exception("FPL API request failed for team %s", team_id)
            raise HTTPException(502, "The FPL website is not responding. Try again later.")

        free = free_transfers
        if free is None:
            free = estimate_free_transfers(team.history["current"], team.history["chips"], SETTINGS["max_free"])

        squad = best_xi(next_gw_squad(preds, team.squad))
        players, gws = wide(preds)
        options, best = recommend(players, team.squad, team.bank, free, SETTINGS)
        base = options[0]["net"]
        return Advice(
            team_id=team_id, gameweeks=gws, bank=team.bank / 10,
            free_transfers=free, free_transfers_estimated=free_transfers is None,
            squad=[SquadPlayer(element=i, **row) for i, row in squad.to_dict("index").items()],
            options=[{"transfers": o["n"], "points": round(o["points"], 1), "hit": o["hit"], "net": round(o["net"], 1),
                      "gain": round(o["net"] - base, 1)} for o in options],
            recommended_transfers=best["n"],
            reasons=explain(best["out"], best["in"], players, gws),
        )
    except HTTPException:
        raise
    except Exception:
        log.exception("advice failed for team %s", team_id)  # details to the log, generic message to the user
        raise HTTPException(500, "Something went wrong. Try again later.")
    finally:
        ADVICE_SLOTS.release()
