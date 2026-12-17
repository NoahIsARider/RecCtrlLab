"""Offline ranking metrics with locked conventions (DESIGN.md §8.1).

AUC and GAUC are always reported together; GAUC only counts users that have both
classes and is weighted by exposure count. NDCG is computed on binary labels and
reported twice: over the full candidate ranking (`ndcg_rank`) and over what the
user actually saw (`ndcg_shown`). The second one is the one the control plane can
change, so it is the one that belongs next to L_effect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.size == 0 or labels.min() == labels.max():
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, labels.size + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < s_sorted.size:
        j = i
        while j + 1 < s_sorted.size and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def gauc(df: pd.DataFrame, label_col: str = "label", score_col: str = "score") -> float:
    total_w = 0.0
    acc = 0.0
    for _, g in df.groupby("user_id", sort=False):
        a = auc(g[label_col].to_numpy(), g[score_col].to_numpy())
        if np.isnan(a):
            continue
        w = len(g)
        acc += a * w
        total_w += w
    return float(acc / total_w) if total_w else float("nan")


def ndcg_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    labels = np.asarray(labels, dtype=np.float64)
    if labels.size == 0:
        return 0.0
    idx = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")[:k]
    gains = (2**labels[idx] - 1) / np.log2(np.arange(2, len(idx) + 2))
    ideal = np.sort(labels)[::-1][:k]
    idcg = ((2**ideal - 1) / np.log2(np.arange(2, len(ideal) + 2))).sum()
    return float(gains.sum() / idcg) if idcg > 0 else 0.0


def ndcg_frame(df: pd.DataFrame, k: int, label_col: str = "label") -> float:
    """Mean NDCG@k over requests already ordered by display rank."""
    vals = []
    for _, g in df.groupby("request_id", sort=False):
        if g[label_col].sum() == 0:
            continue
        scores = -np.arange(len(g), dtype=np.float64)  # preserve given order
        vals.append(ndcg_at_k(g[label_col].to_numpy(), scores, k))
    return float(np.mean(vals)) if vals else float("nan")


def recall_at_k(flags: pd.DataFrame, k: int) -> float:
    hit = flags["hit_at_k"].sum()
    total = flags["n_pos"].sum()
    return float(hit / total) if total else float("nan")


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if probs.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (probs >= lo) & (probs < hi if b < bins - 1 else probs <= hi)
        if not mask.any():
            continue
        total += mask.mean() * abs(labels[mask].mean() - probs[mask].mean())
    return float(total)


def logloss(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1 - eps)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0:
        return float("nan")
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))
