"""Qilin adapter (Chinese semantic alignment).

Qilin ships a recommendation split but no impression log and no explicit
negative feedback, so it never enters E1/E2. Its job in this project is narrow:
supply a Chinese category vocabulary and realistic Chinese session context for
the E4 instruction->delta parser, and give the LLM eval set a domain that is not
translated from English.

The release has been repackaged more than once. The reader accepts either a
parquet or csv interaction table and resolves the user/item/category columns by
candidate name; unknown schemas raise instead of guessing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from adapters.base import register
from adapters.schema import Dataset, ItemTable, validate_interactions

_USER = ["user_id", "user", "uid"]
_ITEM = ["item_id", "item", "iid", "news_id"]
_CAT = ["category", "cat", "category_id", "tags"]
_TS = ["timestamp", "time", "ts"]


def _pick(cols: list[str], names: list[str], required: bool = True) -> str | None:
    for n in names:
        if n in cols:
            return n
    if required:
        raise ValueError(f"none of {names} in {cols}")
    return None


@register("qilin")
def make_qilin(
    path: Path | str = "data/qilin",
    seed: int = 42,
    max_events: int = 0,
    page_size: int = 6,
) -> Dataset:
    path = Path(path)
    cands = sorted(list(path.glob("**/*.parquet")) + list(path.glob("**/*.csv")))
    if not cands:
        raise FileNotFoundError(f"no interaction table under {path}; run scripts/download_data.py qilin")
    frames = []
    for f in cands:
        if f.name.startswith("."):
            continue
        part = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        if set(_USER) & set(part.columns) and set(_ITEM) & set(part.columns):
            frames.append(part)
    if not frames:
        raise ValueError("no file under the Qilin path looks like an interaction table")
    raw = pd.concat(frames, ignore_index=True)

    ucol = _pick(list(raw.columns), _USER)
    icol = _pick(list(raw.columns), _ITEM)
    ccol = _pick(list(raw.columns), _CAT, required=False)
    tcol = _pick(list(raw.columns), _TS, required=False)

    if tcol is not None:
        ts = pd.to_numeric(raw[tcol], errors="coerce").fillna(0).astype("int64")
        ts = np.where(ts > 1e11, ts, ts * 1000)
    else:
        # no timestamps: preserve file order as a synthetic clock, one page per 5min
        ts = (np.arange(len(raw)) // page_size) * 300_000

    cat_of = (
        dict(zip(raw[icol].astype(str), raw[ccol].astype(str)))
        if ccol is not None
        else {}
    )

    df = pd.DataFrame(
        {
            "user_id": raw[ucol].astype(str),
            "item_id": raw[icol].astype(str),
            "ts": ts,
            "is_click": 1,
            "is_like": 0,
            "is_hate": 0,
            "long_view": 1,
            "play_ratio": 1.0,
            "is_rand": 0,
            "tab": "rec",
        }
    )
    # Qilin rows are positive interactions only; group consecutive rows per user
    # into pseudo-pages and sample popularity negatives so the ranker has signal.
    df["request_id"] = df.groupby("user_id").cumcount().floordiv(page_size).astype(str).radd(
        df["user_id"] + ":"
    )
    item_ids = sorted(df["item_id"].unique().tolist())
    pop = df["item_id"].value_counts()
    popularity = np.array([float(pop.get(i, 0.0)) for i in item_ids])
    prob = popularity / popularity.sum()
    rng = np.random.default_rng(seed)

    neg_rows = []
    for rid, g in df.groupby("request_id", sort=False):
        known = set(g["item_id"])
        for iid in rng.choice(item_ids, size=page_size, replace=True, p=prob):
            if iid in known:
                continue
            neg_rows.append((rid, g["user_id"].iloc[0], iid, int(g["ts"].iloc[0]), 0, 0, 0, 0, 0.0, 0, "rec"))
    negs = pd.DataFrame(
        neg_rows,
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
    out = pd.concat([df, negs], ignore_index=True)
    if max_events:
        out = out.sort_values("ts", kind="mergesort").head(max_events)
    out = out.drop_duplicates(["request_id", "item_id"])
    out = validate_interactions(out)

    used_items = sorted(out["item_id"].unique().tolist())
    pop2 = out["item_id"].value_counts()
    popularity2 = np.array([float(pop2.get(i, 0.0)) for i in used_items])
    dim = 16
    emb = np.zeros((len(used_items), dim), dtype=np.float32)
    cat_index = {c: k for k, c in enumerate(sorted({cat_of.get(i, "unknown") for i in used_items}))}
    for i, iid in enumerate(used_items):
        r = np.random.default_rng(abs(hash((seed, iid))) % (2**32))
        v = r.normal(size=dim).astype(np.float32) * 0.4
        v[cat_index[cat_of.get(iid, "unknown")] % dim] += 1.0
        emb[i] = v
    items = ItemTable(
        item_ids=used_items,
        categories=np.array([cat_of.get(i, "unknown") for i in used_items]),
        popularity=popularity2,
        embeddings=emb,
    )
    return Dataset(
        name="qilin",
        interactions=out,
        items=items,
        seed=seed,
        meta={"source": "qilin", "categories": sorted(set(items.categories.tolist()))[:50]},
    )
