"""MovieLens-25M adapter.

MovieLens has ratings, not impressions, and no explicit negative feedback. It is
used only in E0 as a ranking-baseline calibration set: if the control plane is
switched off, our ranker must not be worse than a plain matrix-factorisation-ish
baseline on the same pseudo-requests.

Pseudo-request construction: per user, sort ratings by time, walk in chunks; each
chunk yields one page containing the positively rated items of the chunk plus
popularity-sampled negatives. This is a documented approximation -- it is never
used for the control-plane claims.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from adapters.base import register
from adapters.schema import Dataset, ItemTable, validate_interactions


@register("movielens")
def make_movielens(
    path: Path | str = "data/ml-25m",
    seed: int = 42,
    max_events: int = 0,
    min_rating: int = 4,
) -> Dataset:
    path = Path(path)
    ratings_file = path / "ratings.csv"
    if not ratings_file.exists():
        raise FileNotFoundError(f"{ratings_file} missing; run `python scripts/download_data.py movielens`")
    rng = np.random.default_rng(seed)
    rat = pd.read_csv(ratings_file, usecols=["userId", "movieId", "rating", "timestamp"])
    rat = rat.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    if max_events:
        rat = rat.tail(max_events)

    movies_file = path / "movies.csv"
    genres: dict[str, str] = {}
    if movies_file.exists():
        mv = pd.read_csv(movies_file, usecols=["movieId", "genres"])
        genres = dict(zip(mv["movieId"].astype(str), mv["genres"].astype(str).str.split("|").str[0]))

    item_ids = sorted(rat["movieId"].astype(str).unique().tolist())
    pop = rat[rat["rating"] >= min_rating]["movieId"].astype(str).value_counts()
    popularity = np.array([float(pop.get(i, 0.0)) for i in item_ids])
    p = popularity / popularity.sum()

    rows = []
    for uid, g in rat.groupby("userId", sort=False):
        g = g.reset_index(drop=True)
        for chunk_id in range(0, len(g), 8):
            chunk = g.iloc[chunk_id : chunk_id + 8]
            if (chunk["rating"] >= min_rating).sum() == 0:
                continue
            ts = int(chunk["timestamp"].iloc[0]) * 1000
            request_id = f"ml{uid}:{chunk_id}"
            negs = rng.choice(item_ids, size=int(6 * rng.integers(3, 7)), replace=True, p=p)
            for _, r in chunk.iterrows():
                rows.append(
                    (
                        request_id,
                        f"u{uid}",
                        str(int(r["movieId"])),
                        ts,
                        int(r["rating"] >= min_rating),
                        int(r["rating"] == 5),
                        0,
                        int(r["rating"] >= 4),
                        float(min(r["rating"] / 5.0, 1.0)),
                        0,
                        "rec",
                    )
                )
            for iid in negs:
                rows.append(
                    (request_id, f"u{uid}", iid, ts, 0, 0, 0, 0, 0.0, 0, "rec")
                )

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
    df = df.drop_duplicates(["request_id", "item_id"])
    df = validate_interactions(df)

    dim = 16
    emb = np.zeros((len(item_ids), dim), dtype=np.float32)
    for i, iid in enumerate(item_ids):
        r = np.random.default_rng(abs(hash((seed, iid))) % (2**32))
        emb[i] = r.normal(size=dim)
    items = ItemTable(
        item_ids=item_ids,
        categories=np.array([genres.get(i, "unknown") for i in item_ids]),
        popularity=popularity,
        embeddings=emb,
    )
    return Dataset(name="movielens", interactions=df, items=items, seed=seed, meta={"source": "ml-25m"})
