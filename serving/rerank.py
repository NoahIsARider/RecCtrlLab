"""Rerank pipeline (DESIGN.md §M5).

Order is fixed and non-negotiable:
  1 filter (blacklist / seen) -> 2 quota -> 3 diversity -> 4 control penalties
  -> 5 validation -> 6 output + trace

Every run also computes the counterfactual ranking with the control layer
disabled. `cf_shown - shown` is then, by construction, the set of slots the
control plane actually took away -- that is what Sweep(T) counts, and it is why
the number is attributable instead of confounded with ordinary cutoff.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from adapters.schema import ItemTable
from control.params import Params


@dataclass
class RerankTrace:
    filtered: dict[str, str] = field(default_factory=dict)
    demoted: dict[str, float] = field(default_factory=dict)
    delta_hits: dict[str, float] = field(default_factory=dict)
    dropped_by_cutoff: list[str] = field(default_factory=list)
    diversity_swaps: int = 0
    cf_shown: list[str] = field(default_factory=list)
    suppressed_by_control: dict[str, str] = field(default_factory=dict)

    def reasons(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for reason in self.filtered.values():
            out[reason] = out.get(reason, 0) + 1
        if self.demoted:
            out["demoted"] = out.get("demoted", 0) + len(self.demoted)
        return out


class Reranker:
    def __init__(self, params: Params) -> None:
        self.params = params

    def run(
        self,
        user_id: str,
        candidates: list[str],
        scores: np.ndarray,
        now_ms: int,
        items: ItemTable,
        flags: dict[str, dict[str, float]],
        n_out: int | None = None,
        seen: set[str] | None = None,
        mmr_lambda: float = 0.15,
    ) -> tuple[list[str], np.ndarray, RerankTrace]:
        p = self.params
        trace = RerankTrace()
        seen = seen or set()
        cut = n_out if n_out is not None else p.n_output

        base = [k for k, iid in enumerate(candidates) if iid not in seen]
        base_set = set(base)
        for k in range(len(candidates)):
            if k not in base_set:
                trace.filtered[candidates[k]] = "seen"
        if not base:
            return [], np.zeros(0), trace

        # counterfactual: same pipeline, control layer off
        cf_items, _, cf_swaps = self._rank_and_cut(
            [candidates[k] for k in base], np.asarray(scores)[base], items, mmr_lambda, cut, trace=None
        )

        # 1. filter
        keep = []
        for k in base:
            iid = candidates[k]
            if flags.get(iid, {}).get("blk_hit", 0.0) > 0:
                trace.filtered[iid] = "blacklist"
                continue
            keep.append(k)
        if not keep:
            trace.cf_shown = cf_items
            for iid in cf_items:
                trace.suppressed_by_control[iid] = "blacklist"
            return [], np.zeros(0), trace

        # 3. diversity + 4. control penalties + cutoff
        penalised = np.zeros(len(keep), dtype=np.float64)
        for pos, k in enumerate(keep):
            iid = candidates[k]
            s = float(scores[k])
            f = flags.get(iid, {})
            w = float(f.get("demote_weight", 0.0))
            if w > 0:
                s *= max(0.0, 1.0 - p.penalty_lambda * w)
                trace.demoted[iid] = w
            d = float(f.get("delta_strength", 0.0))
            if d != 0.0:
                s *= 1.0 + (0.3 * d if d > 0 else 0.5 * d)
                trace.delta_hits[iid] = d
            penalised[pos] = s

        out_items, out_scores, _ = self._rank_and_cut(
            [candidates[k] for k in keep], penalised, items, mmr_lambda, cut, trace=trace
        )

        shown = set(out_items)
        trace.cf_shown = cf_items
        for iid in cf_items:
            if iid in shown:
                continue
            if flags.get(iid, {}).get("blk_hit", 0.0) > 0:
                reason = "blacklist"
            elif flags.get(iid, {}).get("delta_strength", 0.0) < 0:
                reason = "delta"
            elif flags.get(iid, {}).get("demote_weight", 0.0) > 0:
                reason = "demote"
            else:
                reason = "ranked_out"
            trace.suppressed_by_control[iid] = reason
        trace.dropped_by_cutoff = [c for c in candidates if c not in shown and c not in trace.filtered]

        assert len(set(out_items)) == len(out_items), "rerank emitted duplicates"
        return out_items, out_scores, trace

    def _rank_and_cut(
        self,
        cands: list[str],
        scores: np.ndarray,
        items: ItemTable,
        lam: float,
        cut: int,
        trace: RerankTrace | None,
    ) -> tuple[list[str], np.ndarray, int]:
        order = self._mmr(cands, scores, items, lam, trace, top_k=cut)
        cut = max(1, min(cut, len(order)))
        picked = [cands[j] for j in order[:cut]]
        return picked, scores[order[:cut]], (trace.diversity_swaps if trace else 0)

    def _mmr(
        self,
        cands: list[str],
        scores: np.ndarray,
        items: ItemTable,
        lam: float,
        trace: RerankTrace | None,
        top_k: int | None = None,
    ) -> list[int]:
        n = len(cands)
        if n <= 1 or lam <= 0:
            return list(np.argsort(-scores, kind="mergesort"))
        norm = scores - scores.min()
        norm = norm / (norm.max() + 1e-9) if norm.max() > norm.min() else np.ones(n)
        vecs = np.stack(
            [items.embedding(c) if items.embedding(c) is not None else np.zeros(items.embeddings.shape[1]) for c in cands]
        )
        sim = vecs @ vecs.T  # one matmul per request instead of O(n^2) python dots
        base_order = list(np.argsort(-norm, kind="mergesort"))
        stop = top_k if top_k is not None else n
        chosen: list[int] = []
        remaining = list(range(n))
        while remaining and len(chosen) < stop:
            if chosen:
                redundancy = sim[chosen].max(axis=0)
                vals = (1 - lam) * norm[remaining] - lam * redundancy[remaining]
            else:
                vals = (1 - lam) * norm[remaining]
            j = int(np.argmax(vals))
            chosen.append(remaining.pop(j))
        if trace is not None:
            trace.diversity_swaps = sum(1 for a, b in zip(chosen, base_order) if a != b)
        return chosen
