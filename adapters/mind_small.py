"""MIND-small adapter.

MIND is the only secondary dataset with a real impression log, which is why it is
used for the E0 calibration row instead of MovieLens when it is available.
`behaviors.tsv` -> one page per ImpressionID, `1`/`0` per candidate is the click
label. There is no explicit dislike, so control-plane curves are all skipped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from adapters.base import register
from adapters.schema import Dataset, ItemTable, validate_interactions


@register("mind_small")
def make_mind(
    path: Path | str = "data/MINDsmall_train",
    seed: int = 42,
    max_events: int = 0,
) -> Dataset:
    path = Path(path)
    beh = path / "behaviors.tsv"
    if not beh.exists():
        raise FileNotFoundError(f"{beh} missing; run `python scripts/download_data.py mind_small`")
    df = pd.read_csv(beh, sep="\t", header=None, names=["impression_id", "user_id", "time", "history", "impressions"])
    df["ts"] = pd.to_datetime(df["time"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce").astype("int64") // 1_000_000

    rows = []
    for r in df.itertuples(index=False):
        parts = str(r.impressions).split()
        if not parts:
            continue
        for p in parts:
            iid, _, label = p.rpartition("-")
            rows.append(
                (
                    f"m{r.impression_id}",
                    f"u{r.user_id}",
                    iid,
                    int(r.ts),
                    int(label),
                    int(label),
                    0,
                    int(label),
                    float(label),
                    0,
                    "rec",
                )
            )
    out = pd.DataFrame(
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
        out = out.sort_values("ts", kind="mergesort").head(max_events)
    out = out.drop_duplicates(["request_id", "item_id"])
    out = validate_interactions(out)

    cats: dict[str, str] = {}
    news = path / "news.tsv"
    if news.exists():
        nw = pd.read_csv(
            news,
            sep="\t",
            header=None,
            usecols=[0, 1],
            names=["item_id", "category"],
        )
        cats = dict(zip(nw["item_id"].astype(str), nw["category"].astype(str)))

    item_ids = sorted(out["item_id"].unique().tolist())
    pop = out["item_id"].value_counts()
    popularity = np.array([float(pop.get(i, 0.0)) for i in item_ids])
    dim = 16
    emb = np.zeros((len(item_ids), dim), dtype=np.float32)
    for i, iid in enumerate(item_ids):
        rng = np.random.default_rng(abs(hash((seed, iid))) % (2**32))
        emb[i] = rng.normal(size=dim)
    items = ItemTable(
        item_ids=item_ids,
        categories=np.array([cats.get(i, "unknown") for i in item_ids]),
        popularity=popularity,
        embeddings=emb,
    )
    return Dataset(name="mind_small", interactions=out, items=items, seed=seed, meta={"source": "MINDsmall"})
