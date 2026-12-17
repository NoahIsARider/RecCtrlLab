"""Multi-channel recall: item-CF, vector, popularity.

In replay the candidate pool is fixed to the logged pool so that labels stay
valid; recall quality is therefore measured separately (E0 diagnostic) by asking
each channel where the clicked items land relative to the full catalogue.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from adapters.schema import ItemTable


@dataclass
class RecallHit:
    item_id: str
    score: float
    source: str


class ItemCF:
    def __init__(self, items: ItemTable, min_cooc: int = 2) -> None:
        self.items = items
        self.min_cooc = min_cooc
        self.sim: dict[str, list[tuple[str, float]]] = {}

    def fit(self, history: pd.DataFrame) -> "ItemCF":
        clicks = history[history["is_click"] > 0]
        if clicks.empty:
            return self
        users = clicks["user_id"].unique()
        items = clicks["item_id"].unique()
        uidx = {u: i for i, u in enumerate(users)}
        iidx = {v: i for i, v in enumerate(items)}
        mat = np.zeros((len(users), len(items)), dtype=np.float32)
        for row in clicks.itertuples(index=False):
            mat[uidx[row.user_id], iidx[row.item_id]] = 1.0
        item_user = mat.T
        norms = np.linalg.norm(item_user, axis=1, keepdims=True)
        normed = item_user / np.clip(norms, 1e-9, None)
        sim = normed @ normed.T
        np.fill_diagonal(sim, 0.0)
        for src_i, src in enumerate(items):
            row = sim[src_i]
            cooc = item_user[src_i] @ item_user.T
            keep = np.where(cooc >= self.min_cooc)[0]
            if keep.size == 0:
                continue
            keep = keep[np.argsort(-row[keep])][:50]
            self.sim[src] = [(items[j], float(row[j])) for j in keep]
        return self

    def recall(self, user_history: list[str], k: int) -> list[RecallHit]:
        agg: dict[str, float] = defaultdict(float)
        for iid in user_history[-20:]:
            for cand, s in self.sim.get(iid, ())[:20]:
                agg[cand] = max(agg[cand], s)
        top = sorted(agg.items(), key=lambda kv: -kv[1])[:k]
        return [RecallHit(i, s, "itemcf") for i, s in top]


class VectorRecall:
    def __init__(self, items: ItemTable) -> None:
        self.items = items

    def recall(self, user_history: list[str], k: int, allowed: np.ndarray | None = None) -> list[RecallHit]:
        vecs = [self.items.embedding(i) for i in user_history[-30:]]
        vecs = [v for v in vecs if v is not None]
        if not vecs:
            return []
        profile = np.mean(vecs, axis=0)
        sims = self.items.embeddings @ profile
        if allowed is not None:
            sims = np.where(allowed, sims, -1e9)
        idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        idx = idx[np.argsort(-sims[idx])]
        seen = set(user_history)
        return [
            RecallHit(self.items.item_ids[j], float(sims[j]), "vector")
            for j in idx
            if self.items.item_ids[j] not in seen
        ]


class Recaller:
    def __init__(self, items: ItemTable, history: pd.DataFrame) -> None:
        self.items = items
        self.itemcf = ItemCF(items).fit(history)
        self.vector = VectorRecall(items)
        counts = history["item_id"].value_counts()
        self.pop = counts.to_numpy(dtype=np.float64)
        self.pop_items = counts.index.to_numpy()
        self._pop_rank = np.array(
            [float(counts.get(i, 0)) for i in items.item_ids], dtype=np.float64
        )

    def recall(
        self,
        user_history: list[str],
        k: int = 200,
        exclude: set[str] | None = None,
        weights: tuple[float, float, float] = (1.0, 1.0, 0.3),
    ) -> list[RecallHit]:
        exclude = exclude or set()
        merged: dict[str, RecallHit] = {}
        per_channel = max(1, k // 2)
        for hit in self.itemcf.recall(user_history, per_channel):
            merged[hit.item_id] = RecallHit(hit.item_id, hit.score * weights[0], "itemcf")
        for hit in self.vector.recall(user_history, per_channel):
            prev = merged.get(hit.item_id)
            score = hit.score * weights[1] + (prev.score if prev else 0.0)
            merged[hit.item_id] = RecallHit(hit.item_id, score, "itemcf+vector" if prev else "vector")
        order = np.argsort(-self._pop_rank)[:per_channel]
        for j in order:
            iid = self.items.item_ids[int(j)]
            if iid in merged:
                continue
            merged[iid] = RecallHit(iid, 0.5 * weights[2], "popularity")
        ranked = sorted(merged.values(), key=lambda h: -h.score)
        return [h for h in ranked if h.item_id not in exclude][:k]

    def hit_rate_at(self, user_history: list[str], positives: list[str], k: int = 200) -> float:
        if not positives:
            return 0.0
        got = {h.item_id for h in self.recall(user_history, k)}
        return len(got & set(positives)) / len(set(positives))
