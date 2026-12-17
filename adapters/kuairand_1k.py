"""KuaiRand-1K adapter (main data source).

The public release ships several CSVs whose column names drift between
snapshots. Rather than hard-coding one release, the adapter resolves columns by
candidate name and fails loudly when a required signal is absent, because a
silently missing `is_hate` would quietly turn E1 into a no-op.

Expected files under `path`:
    log_standard_*.csv      (or log_random_*.csv)  exposure + 12 feedback signals
    video_features_basic_1k.csv                     item tags / duration
    user_features_1k.csv                            optional user covariates
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from adapters.base import register
from adapters.schema import Dataset, ItemTable, validate_interactions

_USER = ["user_id"]
_ITEM = ["item_id", "video_id"]
_CLICK = ["is_click"]
_LIKE = ["is_like"]
_HATE = ["is_hate", "is_dislike"]
_RAND = ["is_rand", "is_random"]
_LONG = ["long_view", "is_long_view"]
_PLAY = ["play_time_ms", "play_time"]
_DUR = ["duration_ms", "video_duration"]
_TS = ["timestamp", "time_ms", "time"]
_DATE = ["date"]
_TAB = ["tab", "event_type"]


def _pick(df: pd.DataFrame, names: list[str], required: bool = True) -> str | None:
    for n in names:
        if n in df.columns:
            return n
    if required:
        raise ValueError(f"none of {names} present; columns are {list(df.columns)[:40]}")
    return None


def _read_logs(path: Path) -> pd.DataFrame:
    files = sorted(path.glob("log_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"no log_*.csv under {path}. Run `python scripts/download_data.py kuairand_1k` first."
        )
    frames = [pd.read_csv(f) for f in files]
    return pd.concat(frames, ignore_index=True)


def _timestamp_ms(df: pd.DataFrame) -> pd.Series:
    ts_name = _pick(df, _TS, required=False)
    if ts_name is not None:
        raw = df[ts_name]
        if np.issubdtype(raw.dtype, np.number):
            vals = raw.astype("float64")
            # seconds vs milliseconds
            return pd.Series(np.where(vals > 1e11, vals, vals * 1000).astype("int64"), index=df.index)
        parsed = pd.to_datetime(raw, errors="coerce", utc=True)
        if parsed.notna().mean() > 0.5:
            return parsed.astype("int64") // 1_000_000
    date_name = _pick(df, _DATE)
    base = pd.to_datetime(df[date_name].astype(str), errors="coerce", utc=True)
    if base.isna().any():
        raise ValueError("could not build timestamps from either `time` or `date`")
    # spread rows inside a day deterministically so pages do not collapse
    jitter = (df.groupby([df[_pick(df, _USER)], date_name]).cumcount() * 137) % 86_400
    return (base.astype("int64") // 1_000_000) + jitter.astype("int64") * 1000


def _item_categories(path: Path, item_ids: list[str]) -> np.ndarray:
    basic = path / "video_features_basic_1k.csv"
    if not basic.exists():
        return np.array(["unknown"] * len(item_ids))
    feat = pd.read_csv(basic)
    iid = _pick(feat, _ITEM)
    tag = _pick(feat, ["tag", "tags", "first_tag"], required=False)
    if tag is None:
        return np.array(["unknown"] * len(item_ids))
    feat[iid] = feat[iid].astype(str)
    feat[tag] = feat[tag].astype(str).str.split(r"[,\s]+").str[0].fillna("unknown")
    mapping = dict(zip(feat[iid], feat[tag]))
    return np.array([mapping.get(i, "unknown") for i in item_ids])


@register("kuairand_1k")
def make_kuairand(
    path: Path | str = "data/kuairand_1k",
    seed: int = 42,
    max_events: int = 0,
) -> Dataset:
    path = Path(path)
    raw = _read_logs(path)

    user_c = _pick(raw, _USER)
    item_c = _pick(raw, _ITEM)
    click_c = _pick(raw, _CLICK)
    like_c = _pick(raw, _LIKE)
    # Required on purpose: a missing dislike signal would silently make E1 a no-op.
    hate_c = _pick(raw, _HATE)
    rand_c = _pick(raw, _RAND, required=False)
    long_c = _pick(raw, _LONG, required=False)
    play_c = _pick(raw, _PLAY, required=False)
    dur_c = _pick(raw, _DUR, required=False)
    tab_c = _pick(raw, _TAB, required=False)

    df = pd.DataFrame(
        {
            "user_id": raw[user_c].astype(str),
            "item_id": raw[item_c].astype(str),
            "ts": _timestamp_ms(raw),
            "is_click": raw[click_c].fillna(0).astype("int8"),
            "is_like": raw[like_c].fillna(0).astype("int8") if like_c else 0,
            "is_hate": raw[hate_c].fillna(0).astype("int8") if hate_c else 0,
            "is_rand": raw[rand_c].fillna(0).astype("int8") if rand_c else 0,
            "long_view": raw[long_c].fillna(0).astype("int8") if long_c else 0,
            "tab": raw[tab_c].astype(str) if tab_c else "rec",
        }
    )
    if play_c and dur_c:
        dur = raw[dur_c].astype("float64").replace(0, np.nan)
        df["play_ratio"] = (raw[play_c].astype("float64") / dur).fillna(0.0).clip(0, 1)
    else:
        df["play_ratio"] = np.where(df["long_view"] > 0, 0.8, 0.15)

    if max_events:
        df = df.sort_values("ts", kind="mergesort").head(max_events)

    # KuaiRand logs carry no page id; exposures sharing user+timestamp form a page.
    df = df.drop_duplicates(["user_id", "item_id", "ts"])
    df["request_id"] = df["user_id"] + ":" + df["ts"].astype(str)
    df = validate_interactions(df)

    item_ids = sorted(df["item_id"].unique().tolist())
    pop = df["item_id"].value_counts()
    popularity = np.array([float(pop.get(i, 0.0)) for i in item_ids])
    categories = _item_categories(path, item_ids)

    # No pretrained item tower is shipped with the release, so embeddings come
    # from a deterministic hash of the item id: reproducible, similarity is
    # meaningless on purpose, and `diffusion: numpy` still exercises the code
    # path. Swap in a real encoder before quoting diffusion numbers.
    dim = 32
    emb = np.zeros((len(item_ids), dim), dtype=np.float32)
    cat_index = {c: k for k, c in enumerate(sorted(set(categories.tolist())))}
    for i, (iid, cat) in enumerate(zip(item_ids, categories)):
        rng = np.random.default_rng(abs(hash((seed, iid))) % (2**32))
        v = rng.normal(size=dim).astype(np.float32) * 0.5
        v[cat_index[cat] % dim] += 1.0
        emb[i] = v

    items = ItemTable(item_ids=item_ids, categories=categories, popularity=popularity, embeddings=emb)
    return Dataset(
        name="kuairand_1k",
        interactions=df,
        items=items,
        seed=seed,
        meta={"source": "kuairand-1k", "released_random_exposure": rand_c is not None},
    )
