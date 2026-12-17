"""Similarity diffusion for negative feedback (Faiss when present, numpy otherwise).

TopK and theta are parameters, not constants: E1 sweeps them precisely because
they trade recall of the intent against collateral suppression.
"""

from __future__ import annotations

import numpy as np

from adapters.schema import ItemTable


class NeighborIndex:
    def __init__(self, items: ItemTable, prefer_faiss: bool = True) -> None:
        self.ids = items.item_ids
        self.emb = np.ascontiguousarray(items.embeddings.astype(np.float32))
        self.dim = self.emb.shape[1]
        self.backend = "numpy"
        self._faiss = None
        if prefer_faiss:
            try:
                import faiss  # type: ignore

                index = faiss.IndexFlatIP(self.dim)
                index.add(self.emb)
                self._faiss = index
                self.backend = "faiss"
            except Exception:
                self._faiss = None

    def search(self, item_id: str, k: int, theta: float) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        idx = self._idx.get(item_id)
        if idx is None:
            return []
        k = min(k + 1, len(self.ids))  # +1 because the seed itself comes back
        if self._faiss is not None:
            sims, ids = self._faiss.search(self.emb[idx : idx + 1], k)
            pairs = list(zip(ids[0].tolist(), sims[0].tolist()))
        else:
            sims = self.emb @ self.emb[idx]
            if k < len(sims):
                part = np.argpartition(-sims, k - 1)[:k]
            else:
                part = np.arange(len(sims))
            pairs = [(int(j), float(sims[j])) for j in part]
            pairs.sort(key=lambda kv: -kv[1])
        out: list[tuple[str, float]] = []
        for j, s in pairs:
            if j == idx or s < theta:
                continue
            out.append((self.ids[j], float(s)))
        return out

    @property
    def _idx(self) -> dict[str, int]:
        cached = getattr(self, "_idx_cache", None)
        if cached is None:
            cached = {iid: i for i, iid in enumerate(self.ids)}
            self._idx_cache = cached
        return cached

    def vector(self, item_id: str) -> np.ndarray | None:
        i = self._idx.get(item_id)
        return None if i is None else self.emb[i]
