"""Synthetic adapter.

Why this exists: `make reproduce` has to run on a machine with no dataset and no
network, and CI has to assert on numbers. The generator mimics the parts of
KuaiRand-1K that the experiments actually depend on -- per-request candidate
pools, random-exposure slots, sparse explicit dislike, long-tailed item
popularity -- so the pipeline and the metric definitions are exercised exactly
as they are on real data.

Numbers produced on synthetic data are *not* claims about KuaiRand. Every run
records `dataset=synthetic` in params.json and the report says so.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from adapters.base import register
from adapters.schema import Dataset, ItemTable, validate_interactions


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@register("synthetic")
def make_synthetic(
    path: Path | str = "data",
    seed: int = 42,
    n_users: int = 400,
    n_items: int = 800,
    n_categories: int = 12,
    dim: int = 16,
    days: int = 30,
    max_events: int = 0,
    centroid_scale: float = 1.0,
    embedding_noise: float = 0.22,
) -> Dataset:
    rng = np.random.default_rng(seed)

    # --- item side: category centroid + idiosyncratic noise -------------------
    # Noise is deliberately small relative to the centroid: real embedding spaces
    # have tight topical clusters, and a diffusion threshold of 0.85 has to mean
    # something. With 0.65 noise almost nothing clears theta and E1 measures zero.
    cat_ids = rng.integers(0, n_categories, size=n_items)
    centroids = rng.normal(size=(n_categories, dim)) * centroid_scale
    item_vec = centroids[cat_ids] + embedding_noise * rng.normal(size=(n_items, dim))
    item_vec /= np.linalg.norm(item_vec, axis=1, keepdims=True)
    zipf = 1.0 / np.power(np.arange(1, n_items + 1), 0.8)
    item_prior = rng.permutation(zipf)
    item_prior = item_prior / item_prior.sum()

    categories = np.array([f"c{c:02d}" for c in cat_ids])

    # --- user side: 2-3 preferred categories + a latent taste vector ----------
    pref_cats = np.array(
        [rng.choice(n_categories, size=int(rng.integers(2, 4)), replace=False) for _ in range(n_users)],
        dtype=object,
    )
    taste = rng.normal(size=(n_users, dim)) * 0.6 * centroid_scale
    for u in range(n_users):
        taste[u] += centroids[pref_cats[u]].mean(axis=0)
    taste /= np.linalg.norm(taste, axis=1, keepdims=True)

    affinity = taste @ item_vec.T  # (n_users, n_items)
    cat_match = np.zeros((n_users, n_items), dtype=bool)
    for u in range(n_users):
        cat_match[u] = np.isin(cat_ids, pref_cats[u])

    day_len = 86_400_000
    start = 1_690_000_000_000
    rows: list[tuple] = []
    seq = 0
    per_user_budget = max(4, int((max_events or 120_000) / n_users / 5.4))

    for u in range(n_users):
        uid = f"u{u:04d}"
        n_requests = int(rng.integers(int(per_user_budget * 0.6), int(per_user_budget * 1.4) + 1))
        # inverse-CDF over a per-user popularity boost: ~100x faster than rng.choice(p=)
        boost = item_prior * (1.0 + 2.5 * cat_match[u])
        cdf = np.cumsum(boost / boost.sum())
        # sessions of 3-9 requests, spread over the window but skewed to evenings
        active_days = rng.choice(days, size=max(1, days // 3), replace=False)
        recent: list[int] = []
        made = 0
        while made < n_requests:
            day = int(rng.choice(active_days))
            hour = int(np.clip(rng.normal(20, 3.2), 6, 23))
            ts0 = start + day * day_len + hour * 3_600_000 + int(rng.integers(0, 3_600_000))
            session = int(min(rng.integers(3, 10), n_requests - made))
            for k in range(session):
                ts = ts0 + k * int(rng.integers(45_000, 240_000))
                is_rand = rng.random() < 0.2
                page = int(rng.integers(4, 9))
                if is_rand:
                    # uniform random exposure: this is the counterfactual channel
                    cand = rng.choice(n_items, size=page, replace=False)
                else:
                    cand = np.unique(np.searchsorted(cdf, rng.random(page * 2)))[:page]
                    if len(cand) < page:
                        extra = rng.choice(n_items, size=page - len(cand), replace=False)
                        cand = np.unique(np.concatenate([cand, extra]))
                    # Feeds re-surface items the user has seen: without this, a
                    # blacklisted item never comes back and Sweep is structurally 0.
                    if recent and rng.random() < 0.45:
                        repeats = min(len(recent), int(rng.integers(1, 3)))
                        repl = rng.choice(np.array(recent), size=repeats, replace=False)
                        cand = np.concatenate([repl, cand[: max(0, page - repeats)]])
                        cand = np.unique(cand)
                rid = f"r{seq:08d}"
                seq += 1
                n_cand = len(cand)
                score = affinity[u, cand] + 0.4 * cat_match[u, cand] + rng.normal(0, 0.25, n_cand)
                p_click = _sigmoid(2.2 * (score - 0.35))
                clicks = (rng.random(n_cand) < p_click).astype(np.int8)
                plays = np.where(
                    clicks == 1,
                    np.clip(rng.beta(2.3 + 2.0 * np.maximum(score, 0), 2.0), 0, 1),
                    np.clip(rng.beta(1.0, 6.0, n_cand), 0, 1),
                )
                for j, iid in enumerate(cand):
                    clicked = int(clicks[j])
                    play = float(plays[j])
                    long_view = int(play > 0.6)
                    like = int(clicked and play > 0.75 and rng.random() < 0.55)
                    # explicit dislike is rare: ~1.4% of exposures, mostly on bad clicks
                    if clicked:
                        hate = int(play < 0.2 and rng.random() < 0.22)
                    else:
                        hate = int(rng.random() < 0.006)
                    recent.append(int(iid))
                    if len(recent) > 120:
                        recent = recent[-120:]
                    rows.append(
                        (
                            rid,
                            uid,
                            f"i{int(iid):05d}",
                            ts,
                            clicked,
                            like,
                            hate,
                            long_view,
                            round(play, 4),
                            int(is_rand),
                            "rec" if rng.random() < 0.8 else "hot",
                        )
                    )
                made += 1

    df = pd.DataFrame(
        rows,
        columns=[
            "request_id",
            "user_id",
            "item_id",
            "ts",
            "is_click",
            "is_like",
            "is_hate",
            "long_view",
            "play_ratio",
            "is_rand",
            "tab",
        ],
    )
    if max_events:
        df = df.sort_values("ts", kind="mergesort").head(max_events)
    df = validate_interactions(df)

    item_ids = [f"i{i:05d}" for i in range(n_items)]
    pop = df["item_id"].value_counts()
    popularity = np.array([float(pop.get(i, 0.0)) for i in item_ids], dtype=np.float64)
    items = ItemTable(
        item_ids=item_ids,
        categories=categories,
        popularity=popularity,
        embeddings=item_vec.astype(np.float32),
    )
    return Dataset(
        name="synthetic",
        interactions=df,
        items=items,
        seed=seed,
        meta={"users": n_users, "items": n_items, "categories": n_categories, "days": days},
    )


@register("synthetic_hard")
def make_synthetic_hard(
    path: Path | str = "data",
    seed: int = 42,
    n_users: int = 400,
    n_items: int = 800,
    n_categories: int = 12,
    dim: int = 16,
    days: int = 30,
    max_events: int = 0,
) -> Dataset:
    """Same generator, closer category centroids so diffusion theta can bind.

    Used only by E1's theta-geometry audit. The default `synthetic` adapter is
    unchanged, so the headline frontier remains reproducible as published.
    """
    ds = make_synthetic(
        path=path,
        seed=seed,
        n_users=n_users,
        n_items=n_items,
        n_categories=n_categories,
        dim=dim,
        days=days,
        max_events=max_events,
        centroid_scale=0.55,
        embedding_noise=0.15,
    )
    return replace(
        ds,
        name="synthetic_hard",
        meta={
            **ds.meta,
            "embedding_geometry": "hard_negatives",
            "centroid_scale": 0.55,
            "embedding_noise": 0.15,
        },
    )
