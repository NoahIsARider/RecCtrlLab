"""FastAPI surface for the demo UI and for scripted checks."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from control.delta import DeltaError
from llm.parser import make_parser
from web.state import ROOT, get_live, reset

STATIC = Path(__file__).resolve().parent / "static"
RUNS = ROOT / "runs"
REPORT = ROOT / "report"
_REPLAY_LOCK = threading.Lock()  # /api/replay swaps live control state briefly

app = FastAPI(title="rec-control-lab", docs_url="/api/docs", openapi_url="/api/openapi.json")
if STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


class FeedbackIn(BaseModel):
    user_id: str
    item_id: str
    kind: str = "dislike"


class InstructionIn(BaseModel):
    user_id: str
    text: str


@app.get("/healthz")
def healthz() -> dict[str, bool]:
    return {"ok": True}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/state")
def state() -> dict[str, Any]:
    live = get_live()
    now = live.now()
    p = live.params
    return {
        "dataset": live.dataset.name,
        "events": int(len(live.dataset.interactions)),
        "items": len(live.dataset.items),
        "users": live.dataset.users[:40],
        "model_ver": live.ranker.version,
        "params_digest": p.digest(),
        "mechanisms": p.mechanisms.as_dict(),
        "params": {
            "blk_ttl_s": p.blk_ttl,
            "demote_ttl_s": p.demote_ttl,
            "diff_topk": p.diff_topk,
            "diff_theta": p.diff_theta,
            "penalty_lambda": p.penalty_lambda,
            "W": p.W,
            "delta": p.delta,
            "T": p.T,
        },
        "control": live.control.counts(now),
        "deltas": [d.as_dict() for d in live.control.deltas.versions][-5:],
        "events_log": live.events[-30:],
    }


@app.get("/api/rec")
def rec(user_id: str, n: int = 12) -> dict[str, Any]:
    live = get_live()
    now = live.now()
    res = live.recommend(user_id, n)
    rows = []
    for rank, item_id in enumerate(res["items"]):
        rows.append(
            {
                "rank": rank + 1,
                "item_id": item_id,
                "category": live.dataset.items.category_of(item_id),
                "score": round(res["scores"][rank], 5),
                "demote": round(res["flags"].get(item_id, {}).get("demote_weight", 0.0), 4),
            }
        )
    live.last = {"user_id": user_id, "request_id": res["request_id"]}
    return {
        "request_id": res["request_id"],
        "user_id": user_id,
        "items": rows,
        "suppressed": res["suppressed"],
        "timings": {k: round(v, 3) for k, v in res["timings"].items()},
        "versions": res["versions"],
        "control": live.control.counts(now),
    }


@app.post("/api/feedback")
def feedback(body: FeedbackIn) -> dict[str, Any]:
    live = get_live()
    now = live.now()
    out = live.feedback(body.user_id, body.item_id, now, body.kind)
    live.feat_state.apply(body.user_id, body.item_id, now, 0)
    live.log("feedback", {"user_id": body.user_id, "item_id": body.item_id, "kind": body.kind})
    return {
        "blocked": out.blocked,
        "demoted": [{"item_id": i, "similarity": round(s, 4)} for i, s in out.demoted][:20],
        "n_demoted": len(out.demoted),
        "version": out.version,
        "latency_ms": round(out.latency_ms, 3),
        "control": live.control.counts(now),
    }


@app.post("/api/instruction")
def instruction(body: InstructionIn) -> dict[str, Any]:
    live = get_live()
    now = live.now()
    parser = make_parser("rule", vocabulary=set(live.dataset.items.categories))
    try:
        delta = parser.parse(
            body.text,
            user_id=body.user_id,
            version=live.control.deltas.next_version(),
            ttl_s=live.params.delta_ttl,
            parsed_at=now,
        )
        live.control.apply_delta(delta)
    except DeltaError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    live.log("instruction", {"user_id": body.user_id, "text": body.text, "version": delta.version})
    return {"delta": delta.as_dict(), "scope": "single turn, structured delta only"}


@app.get("/api/replay")
def replay_instruction(user_id: str, item_id: str) -> dict[str, Any]:
    """Replay one request with and without the current control state."""
    live = get_live()
    now = live.now()
    with _REPLAY_LOCK:
        with_control = live.recommend(user_id, 10)
        saved = live.control.params.mechanisms
        live.control.params = live.control.params.replace(
            mechanisms=saved.replace(rule_block=False, llm_delta=False)
        )
        try:
            without = live.recommend(user_id, 10)
        finally:
            live.control.params = live.control.params.replace(mechanisms=saved)
    with_items = set(with_control["items"])
    without_items = set(without["items"])
    return {
        "requested_item": item_id,
        "item_with_control": item_id in with_items,
        "item_without_control": item_id in without_items,
        "with_control": with_control["items"],
        "without_control": without["items"],
        "delta": sorted(without_items - with_items),
    }


@app.get("/api/runs")
def runs() -> dict[str, Any]:
    out = []
    if RUNS.exists():
        for metrics_path in sorted(RUNS.glob("*/*/metrics.json")):
            try:
                m = json.loads(metrics_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            out.append(
                {
                    "exp": metrics_path.parent.parent.name,
                    "cell": metrics_path.parent.name,
                    "auc": m.get("offline", {}).get("auc"),
                    "gauc": m.get("offline", {}).get("gauc"),
                    "sweep": m.get("control", {}).get("sweep", {}).get("total"),
                    "cdr": m.get("control", {}).get("cdr", {}).get("content"),
                    "l_effect": m.get("control", {}).get("l_effect", {}).get("median_lag"),
                    "p99": m.get("engine", {}).get("latency", {}).get("total_ms", {}).get("p99"),
                }
            )
    return {"runs": out}


@app.get("/api/run/{exp}/{cell}")
def run_detail(exp: str, cell: str) -> JSONResponse:
    path = RUNS / exp / cell / "metrics.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="no such run")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/consistency")
def consistency() -> JSONResponse:
    path = REPORT / "E3_consistency.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="run E3 first")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/figures/{name}")
def figure(name: str) -> FileResponse:
    path = REPORT / name
    if not path.exists() or path.suffix != ".png":
        raise HTTPException(status_code=404, detail="no such figure")
    return FileResponse(path)


@app.post("/api/reset")
def do_reset() -> dict[str, bool]:
    reset()
    return {"ok": True}
