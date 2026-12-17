"""Control plane state: blacklist, diffusion demotion, delta chain, versioning.

This is the only place that writes control state. The data plane reads it through
four accessors, so an ablation is a switch flip rather than a code path change.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from control.delta import DeltaChain, DeltaVersion
from control.diffusion import NeighborIndex
from control.params import Params
from control.store import KV, LocalKV


@dataclass
class FeedbackOutcome:
    user_id: str
    item_id: str
    ts: int
    blocked: bool
    demoted: list[tuple[str, float]]
    version: int
    latency_ms: float
    mechanism: str
    event_id: str = ""


@dataclass
class ControlState:
    params: Params
    store: KV = field(default_factory=LocalKV)
    index: NeighborIndex | None = None
    deltas: DeltaChain = field(default_factory=DeltaChain)
    version: int = 0
    latency_ms: list[float] = field(default_factory=list)
    diff_sizes: list[int] = field(default_factory=list)

    # ---- write path ------------------------------------------------------
    def apply_feedback(
        self, user_id: str, item_id: str, ts: int, kind: str = "dislike", event_id: str = ""
    ) -> FeedbackOutcome:
        t0 = time.perf_counter()
        p = self.params
        blocked = False
        demoted: list[tuple[str, float]] = []
        mechanism = "none"

        if p.mechanisms.rule_block:
            self.store.set(f"blk:{user_id}:{item_id}", {"kind": kind, "ts": ts}, ts + p.blk_ttl * 1000.0)
            blocked = True
            mechanism = "rule_block"
            if self.index is not None and p.diff_topk > 0:
                for nid, sim in self.index.search(item_id, p.diff_topk, p.diff_theta):
                    self.store.set(
                        f"demote:{user_id}:{nid}",
                        {"w": sim, "seed": item_id, "ts": ts},
                        ts + p.demote_ttl * 1000.0,
                    )
                    demoted.append((nid, sim))
                mechanism = "rule_block+diffusion"

        self.version += 1
        latency = (time.perf_counter() - t0) * 1000.0
        self.latency_ms.append(latency)
        self.diff_sizes.append(len(demoted))
        return FeedbackOutcome(
            user_id=user_id,
            item_id=item_id,
            ts=ts,
            blocked=blocked,
            demoted=demoted,
            version=self.version,
            latency_ms=latency,
            mechanism=mechanism,
            event_id=event_id,
        )

    def apply_delta(self, delta: DeltaVersion, override: bool = False) -> DeltaVersion:
        out = self.deltas.add(delta, override=override)
        self.version += 1
        return out

    # ---- read path -------------------------------------------------------
    def blocked(self, user_id: str, item_id: str, now_ms: float) -> bool:
        if not self.params.mechanisms.rule_block:
            return False
        return self.store.get(f"blk:{user_id}:{item_id}", now_ms) is not None

    def demote_weight(self, user_id: str, item_id: str, now_ms: float) -> float:
        if not self.params.mechanisms.rule_block:
            return 0.0
        v = self.store.get(f"demote:{user_id}:{item_id}", now_ms)
        return 0.0 if v is None else float(v.get("w", 0.0))

    def delta_strength(self, user_id: str, now_ms: float, category: str) -> float:
        if not self.params.mechanisms.llm_delta:
            return 0.0
        return self.deltas.signed_strength(user_id, now_ms, category)

    def control_flags(self, user_id: str, item_id: str, now_ms: float, category: str) -> dict[str, float]:
        blk = 1.0 if self.blocked(user_id, item_id, now_ms) else 0.0
        return {
            "blk_hit": blk,
            "demote_weight": self.demote_weight(user_id, item_id, now_ms),
            "delta_strength": self.delta_strength(user_id, now_ms, category),
        }

    # ---- introspection ---------------------------------------------------
    def counts(self, now_ms: float) -> dict[str, int]:
        blk = self.store.scan("blk:", now_ms)
        dem = self.store.scan("demote:", now_ms)
        return {
            "blacklist_keys": len(blk),
            "demote_keys": len(dem),
            "delta_versions": len(self.deltas),
            "version": self.version,
        }

    def latency_p99(self) -> float:
        if not self.latency_ms:
            return 0.0
        arr = sorted(self.latency_ms)
        return float(arr[min(len(arr) - 1, int(round(0.99 * (len(arr) - 1))))])

    def as_debug(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "params_digest": self.params.digest(),
            "mechanisms": self.params.mechanisms.as_dict(),
            "deltas": [v.as_dict() for v in self.deltas.versions][-5:],
        }
