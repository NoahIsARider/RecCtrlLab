"""Serving orchestration: control snapshot -> recall -> features -> rank -> rerank.

Latency is timed per stage on the real clock, so P99 numbers belong to this
implementation rather than to a model of it. Network and serialisation are out of
scope and the report says so.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from adapters.schema import Dataset, ItemTable
from control.params import Params
from control.state import ControlState
from features.compute import FeatureState, feature_frame, version_tag
from serving.ranker import Ranker
from serving.recall import Recaller
from serving.rerank import RerankTrace, Reranker


@dataclass
class RecResult:
    request_id: str
    user_id: str
    ts: int
    candidates: list[str]
    items: list[str]
    scores: list[float]
    frame: pd.DataFrame
    trace: RerankTrace
    timings: dict[str, float]
    versions: dict[str, str]
    flags: dict[str, dict[str, float]] = field(default_factory=dict)
    raw_scores: list[float] = field(default_factory=list)

    @property
    def suppressed(self) -> list[str]:
        shown = set(self.items)
        return [c for c in self.candidates if c not in shown]


class Recommender:
    def __init__(
        self,
        dataset: Dataset,
        params: Params,
        control: ControlState,
        feat_state: FeatureState,
        ranker: Ranker,
        recaller: Recaller | None = None,
    ) -> None:
        self.dataset = dataset
        self.items: ItemTable = dataset.items
        self.params = params
        self.control = control
        self.feat_state = feat_state
        self.ranker = ranker
        self.reranker = Reranker(params)
        self.recaller = recaller
        self.feat_ver = version_tag()
        self._request_counter = 0

    # ---- request path ----------------------------------------------------
    def recommend(
        self,
        user_id: str,
        now_ms: int,
        candidates: list[str] | None = None,
        is_rand: bool = False,
        n_out: int | None = None,
        filter_seen: bool = False,
        exp_id: str = "",
        with_features: bool = True,
    ) -> RecResult:
        t_start = time.perf_counter()
        rec_ms = 0.0
        if candidates is None:
            if self.recaller is None:
                raise ValueError("candidates not supplied and no recaller configured")
            history = self._history(user_id)
            candidates = [h.item_id for h in self.recaller.recall(history, self.params.n_candidates)]
        t_recall = time.perf_counter()
        rec_ms = (t_recall - t_start) * 1000.0

        seen = set(self._history(user_id)) if filter_seen else set()
        t_ctl0 = time.perf_counter()
        flags = {
            iid: self.control.control_flags(user_id, iid, now_ms, self.items.category_of(iid))
            for iid in candidates
        }
        cur_delta = self.control.deltas.current(user_id, now_ms)
        ctl_ms = (time.perf_counter() - t_ctl0) * 1000.0
        if with_features:
            frame = feature_frame(
                self.feat_state,
                user_id,
                candidates,
                now_ms,
                is_rand=is_rand,
                realtime=self.params.mechanisms.realtime_feat,
                control_of=flags,
            )
        else:
            frame = pd.DataFrame(index=range(len(candidates)))
        t_frame = time.perf_counter()

        scores = self.ranker.predict(frame) if with_features else np.zeros(len(candidates))
        t_rank = time.perf_counter()

        items, out_scores, trace = self.reranker.run(
            user_id=user_id,
            candidates=candidates,
            scores=np.asarray(scores, dtype=np.float64),
            now_ms=now_ms,
            items=self.items,
            flags=flags,
            n_out=n_out,
            seen=seen,
        )
        t_end = time.perf_counter()

        self._request_counter += 1
        versions = {
            "model_ver": self.ranker.version,
            "feat_ver": self.feat_ver,
            "delta_ver": cur_delta.version if cur_delta else "",
            "exp_id": exp_id,
        }
        return RecResult(
            request_id=f"q{self._request_counter:08d}-{uuid.uuid4().hex[:6]}",
            user_id=user_id,
            ts=int(now_ms),
            candidates=list(candidates),
            items=items,
            scores=[float(s) for s in out_scores],
            frame=frame,
            trace=trace,
            timings={
                "control_ms": ctl_ms,
                "recall_ms": rec_ms,
                "feature_ms": (t_frame - t_recall) * 1000.0,
                "rank_ms": (t_rank - t_frame) * 1000.0,
                "rerank_ms": (t_end - t_rank) * 1000.0,
                "total_ms": (t_end - t_start) * 1000.0,
            },
            versions=versions,
            flags=flags,
            raw_scores=[float(s) for s in np.asarray(scores, dtype=np.float64)],
        )

    # ---- state maintenance ----------------------------------------------
    def _history(self, user_id: str) -> list[str]:
        return [iid for _, iid, _, _ in self.feat_state.recent.get(user_id, ())]

    def observe(self, user_id: str, item_id: str, ts: int, clicked: int) -> None:
        self.feat_state.apply(user_id, item_id, ts, clicked)

    def feedback(self, user_id: str, item_id: str, ts: int, kind: str = "dislike"):
        return self.control.apply_feedback(user_id, item_id, ts, kind)

    def swap_model(self, ranker: Ranker) -> None:
        self.ranker = ranker

    def counts(self, now_ms: int) -> dict[str, int]:
        return self.control.counts(now_ms)
