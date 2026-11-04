"""Response shapes. FastAPI validates every response against these and documents them at /docs."""

from typing import Literal

from pydantic import BaseModel

Position = Literal["GK", "DEF", "MID", "FWD"]


class PlayerGameweek(BaseModel):
    element: int
    name: str
    team: int
    position: Position
    price: float
    GW: int
    n_fixtures: int
    n_home: int
    pred_points: float
    availability: float
    exp_minutes: float
    limited_data: bool
    news: str


class PredictionPage(BaseModel):
    total: int  # rows matching the filters, before paging
    limit: int
    offset: int
    items: list[PlayerGameweek]


class SquadPlayer(PlayerGameweek):
    role: Literal["XI", "bench GK", "bench 1", "bench 2", "bench 3"]
    captain: bool
    vice_captain: bool


class TransferOption(BaseModel):
    transfers: int
    points: float  # predicted XI points over the gameweeks (captain doubled)
    hit: int
    net: float     # points - hit
    gain: float    # net vs making no transfer


class Advice(BaseModel):
    team_id: int
    gameweeks: list[int]
    bank: float
    free_transfers: int
    free_transfers_estimated: bool
    squad: list[SquadPlayer]  # current squad, best XI + bench for the next gameweek
    options: list[TransferOption]
    recommended_transfers: int
    reasons: list[str]        # one plain-English line per recommended transfer
