import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

import fpl.api.main as api
from fpl.advisor.team import Team, TeamNotFound

SHAPE = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3


@pytest.fixture
def client(tmp_path, monkeypatch) -> TestClient:
    """A tiny predictions.csv: a legal 15-man squad (ids 1-15) plus one strong, cheap midfielder (id 99)."""
    rows = []
    for gw in [10, 11]:
        for i, pos in enumerate(SHAPE, start=1):
            rows.append(
                {
                    "element": i,
                    "name": f"P{i}",
                    "team": i,
                    "position": pos,
                    "price": 5.0,
                    "GW": gw,
                    "n_fixtures": 1,
                    "n_home": 1,
                    "pred_points": float(i % 5),
                    "availability": 1.0,
                    "exp_minutes": 90.0,
                    "limited_data": False,
                    "news": None,
                    "status": "a",
                }
            )
        rows.append(
            {
                "element": 99,
                "name": "Star",
                "team": 20,
                "position": "MID",
                "price": 5.0,
                "GW": gw,
                "n_fixtures": 1,
                "n_home": 1,
                "pred_points": 9.0,
                "availability": 1.0,
                "exp_minutes": 90.0,
                "limited_data": False,
                "news": None,
                "status": "a",
            }
        )
    path = tmp_path / "predictions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    monkeypatch.setattr(api, "PREDICTIONS", path)

    def fake_team(team_id: int) -> Team:
        if team_id == 404:
            raise TeamNotFound("no such team")
        if team_id == 502:
            raise requests.ConnectionError("FPL down")
        history = {"current": [{"event": 1, "event_transfers": 0}], "chips": []}  # -> 1 free transfer
        return Team(team_id, set(range(1, 16)), bank=0, history=history)

    monkeypatch.setattr(api, "load_team", fake_team)
    return TestClient(api.app)


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_predictions_default_gw_sorted_and_paged(client: TestClient) -> None:
    body = client.get("/predictions", params={"limit": 3}).json()
    assert body["total"] == 16 and len(body["items"]) == 3
    assert {r["GW"] for r in body["items"]} == {10}
    assert body["items"][0]["name"] == "Star"
    points = [r["pred_points"] for r in body["items"]]
    assert points == sorted(points, reverse=True)


def test_predictions_filters(client: TestClient) -> None:
    body = client.get("/predictions", params={"gw": 11, "position": "GK"}).json()
    assert body["total"] == 2 and {r["position"] for r in body["items"]} == {"GK"}


@pytest.mark.parametrize("params", [{"gw": 0}, {"gw": 39}, {"position": "XXX"}, {"limit": 1000}, {"offset": -1}])
def test_predictions_rejects_bad_input(client: TestClient, params: dict) -> None:
    assert client.get("/predictions", params=params).status_code == 422


def test_advice(client: TestClient) -> None:
    body = client.get("/advice/123").json()
    assert body["free_transfers"] == 1 and body["free_transfers_estimated"]
    xi = [p for p in body["squad"] if p["role"] == "XI"]
    assert len(body["squad"]) == 15 and len(xi) == 11
    assert sum(p["captain"] for p in xi) == 1 and sum(p["vice_captain"] for p in xi) == 1
    assert body["recommended_transfers"] == 1  # buy "Star" with the free transfer
    assert len(body["reasons"]) == 1 and "-> Star (MID)" in body["reasons"][0]
    assert body["options"][0] == {
        "transfers": 0,
        "points": body["options"][0]["points"],
        "hit": 0,
        "net": body["options"][0]["points"],
        "gain": 0.0,
    }


def test_advice_free_transfer_override(client: TestClient) -> None:
    body = client.get("/advice/123", params={"free_transfers": 0}).json()
    assert body["free_transfers"] == 0 and not body["free_transfers_estimated"]
    assert body["options"][1]["hit"] == 4


@pytest.mark.parametrize(
    "url", ["/advice/0", "/advice/-1", "/advice/abc", "/advice/999999999999", "/advice/123?free_transfers=6"]
)
def test_advice_rejects_bad_input(client: TestClient, url: str) -> None:
    assert client.get(url).status_code == 422


def test_advice_unknown_team_is_404(client: TestClient) -> None:
    response = client.get("/advice/404")
    assert response.status_code == 404 and response.json() == {"detail": "Team not found."}


def test_advice_fpl_down_is_generic_502(client: TestClient) -> None:
    response = client.get("/advice/502")
    assert response.status_code == 502 and "FPL down" not in response.text


def test_missing_predictions_is_503(client: TestClient, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(api, "PREDICTIONS", tmp_path / "nope.csv")
    assert client.get("/predictions").status_code == 503
    assert client.get("/advice/123").status_code == 503


def test_cors_allows_only_the_frontend(client: TestClient) -> None:
    ok = client.get("/health", headers={"Origin": "http://localhost:3000"})
    bad = client.get("/health", headers={"Origin": "https://evil.example"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "access-control-allow-origin" not in bad.headers
