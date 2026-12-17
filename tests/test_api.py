from __future__ import annotations

import json
import sys

from fastapi.testclient import TestClient

from web.app import app

client = TestClient(app)


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"ok": True}


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "rec-control-lab" in r.text
    assert "not an A/B test" in r.text


def test_state_endpoint():
    r = client.get("/api/state")
    assert r.status_code == 200
    body = r.json()
    assert body["dataset"]
    assert "mechanisms" in body
    assert body["users"]


def test_recommend_and_feedback_loop():
    state = client.get("/api/state").json()
    user = state["users"][0]
    rec = client.get("/api/rec", params={"user_id": user, "n": 5}).json()
    assert len(rec["items"]) == 5
    item = rec["items"][0]["item_id"]
    fb = client.post("/api/feedback", json={"user_id": user, "item_id": item, "kind": "dislike"}).json()
    assert fb["blocked"] is True
    assert fb["latency_ms"] >= 0.0
    after = client.get("/api/rec", params={"user_id": user, "n": 5}).json()
    assert item not in [i["item_id"] for i in after["items"]]


def test_replay_diff_endpoint():
    state = client.get("/api/state").json()
    user = state["users"][0]
    item = client.get("/api/rec", params={"user_id": user, "n": 3}).json()["items"][0]["item_id"]
    r = client.get("/api/replay", params={"user_id": user, "item_id": item})
    assert r.status_code == 200
    body = r.json()
    assert body["requested_item"] == item
    assert isinstance(body["with_control"], list)
    assert isinstance(body["without_control"], list)
    assert isinstance(body["delta"], list)


def test_run_detail_endpoint(monkeypatch, tmp_path):
    cell = tmp_path / "E0" / "unit"
    cell.mkdir(parents=True)
    (cell / "metrics.json").write_text(json.dumps({"offline": {"auc": 0.5}}), encoding="utf-8")
    monkeypatch.setattr(sys.modules["web.app"], "RUNS", tmp_path)
    r = client.get("/api/run/E0/unit")
    assert r.status_code == 200
    assert r.json()["offline"]["auc"] == 0.5


def test_instruction_returns_delta():
    user = client.get("/api/state").json()["users"][1]
    r = client.post("/api/instruction", json={"user_id": user, "text": "stop recommending c03"})
    assert r.status_code == 200
    body = r.json()
    assert body["delta"]["ops"]
    assert body["delta"]["ops"][0]["op"] == "down"
