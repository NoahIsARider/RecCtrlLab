"""Live serving state for the demo UI.

One process, one user-visible clock. The demo is a toy: it exists so that a
dislike can be clicked and the next page can be inspected, not to pretend there
is traffic.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from adapters.cache import load_dataset
from adapters.schema import Dataset, time_split
from control.diffusion import NeighborIndex
from control.params import Params
from control.state import ControlState
from control.store import make_store
from features.compute import FeatureConfig, FeatureState
from serving.ranker import Ranker
from serving.recall import Recaller
from serving.service import Recommender
from replay.simulator import train_initial_ranker

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "artifacts" / "model"


@dataclass
class Live:
    dataset: Dataset
    params: Params
    control: ControlState
    feat_state: FeatureState
    ranker: Ranker
    rec: Recommender
    clock_start: float
    sim_start: int
    events: list[dict] = field(default_factory=list)
    last: dict = field(default_factory=dict)

    def now(self) -> int:
        return self.sim_start + int((time.time() - self.clock_start) * 1000)

    def log(self, kind: str, payload: dict) -> None:
        self.events.append({"kind": kind, "ts": self.now(), **payload})
        if len(self.events) > 200:
            self.events = self.events[-200:]

    # ---- request helpers used by the API layer ---------------------------
    def recommend(self, user_id: str, n: int = 12) -> dict:
        res = self.rec.recommend(user_id=user_id, now_ms=self.now(), n_out=n)
        return {
            "request_id": res.request_id,
            "items": res.items,
            "scores": res.scores,
            "flags": {k: v for k, v in res.flags.items() if any(v.values())},
            "suppressed": [
                {"item_id": i, "reason": r} for i, r in res.trace.suppressed_by_control.items() if r != "ranked_out"
            ],
            "timings": res.timings,
            "versions": res.versions,
        }

    def feedback(self, user_id: str, item_id: str, ts: int, kind: str = "dislike"):
        return self.rec.feedback(user_id, item_id, ts, kind)


_lock = threading.Lock()
_live: Live | None = None


def _load_or_train(ds: Dataset, params: Params) -> Ranker:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if (MODEL_DIR / "latest.json").exists():
        try:
            return Ranker.load(MODEL_DIR, params)
        except Exception:
            pass
    train_df, _ = time_split(ds.interactions, params.train_ratio)
    ids = set(train_df["request_id"].unique())
    reqs = [r for r in ds.requests() if r.request_id in ids]
    ranker = train_initial_ranker(ds, params, reqs)
    ranker.save(MODEL_DIR)
    return ranker


def get_live() -> Live:
    global _live
    if _live is not None:
        return _live
    with _lock:
        if _live is not None:
            return _live
        params = Params.load(overrides={"max_requests": 1500})
        ds = load_dataset(params.adapter, params.path, seed=params.seed, max_events=params.max_events)
        ranker = _load_or_train(ds, params)
        feat = FeatureState(ds.items, FeatureConfig(context_window_s=int(params.context_window)))
        warm = ds.interactions.sort_values("ts").head(30_000)
        feat.apply_frame(warm)
        control = ControlState(params=params, store=make_store(), index=NeighborIndex(ds.items, prefer_faiss=False))
        recaller = Recaller(ds.items, warm)
        rec = Recommender(ds, params, control, feat, ranker, recaller)
        sim_start = int(warm["ts"].max()) + 60_000
        _live = Live(
            dataset=ds,
            params=params,
            control=control,
            feat_state=feat,
            ranker=ranker,
            rec=rec,
            clock_start=time.time(),
            sim_start=sim_start,
        )
        return _live


def reset() -> None:
    global _live
    with _lock:
        _live = None
