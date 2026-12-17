"""Point-in-time sample generation and the ASOF audit.

`build_samples(..., mode="pit")` walks the event log in timestamp order and only
ever shows `features.compute` state that existed strictly before the request
timestamp. `mode="latest"` deliberately joins each request to the *end-of-window*
feature state, which is how most naive pipelines leak the future; the difference
between the two is the E3 headline number.

The duckdb ASOF query is used as an independent audit of an already-materialised
feature table, not as a second feature implementation.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from adapters.schema import Dataset, ItemTable, Request
from features.compute import FEATURE_COLUMNS, FeatureConfig, FeatureState

META_COLUMNS = ["request_id", "user_id", "item_id", "ts", "is_rand", "label", "hate"]


def _requests_frame(requests: list[Request]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "request_id": [r.request_id for r in requests],
            "user_id": [r.user_id for r in requests],
            "ts": [r.ts for r in requests],
            "is_rand": [int(r.is_rand) for r in requests],
        }
    )


def build_samples(
    interactions: pd.DataFrame,
    items: ItemTable,
    requests: list[Request],
    cfg: FeatureConfig | None = None,
    realtime: bool = True,
    mode: str = "pit",
) -> pd.DataFrame:
    cfg = cfg or FeatureConfig()
    if mode not in {"pit", "latest"}:
        raise ValueError("mode must be 'pit' or 'latest'")

    ordered = interactions.sort_values("ts", kind="mergesort").reset_index(drop=True)
    ev_ts = ordered["ts"].to_numpy()
    ev_user = ordered["user_id"].to_numpy()
    ev_item = ordered["item_id"].to_numpy()
    ev_click = ordered["is_click"].to_numpy()

    # Page lookup via one factorize + stable sort. A groupby over ~20k groups
    # allocates one DataFrame each and dominates the whole run; this does not.
    rid_codes, rid_uniques = pd.factorize(interactions["request_id"].to_numpy())
    order = np.argsort(rid_codes, kind="stable")
    sorted_codes = rid_codes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1]
    ends = np.r_[starts[1:], len(order)]
    item_np = interactions["item_id"].to_numpy()[order]
    click_np = interactions["is_click"].to_numpy()[order]
    hate_np = interactions["is_hate"].to_numpy()[order]
    slices: dict[str, tuple[int, int]] = {
        rid_uniques[c]: (int(s), int(e)) for c, s, e in zip(sorted_codes[starts], starts, ends)
    }
    req_df = _requests_frame(requests).sort_values("ts", kind="mergesort").reset_index(drop=True)

    state = FeatureState(items=items, cfg=cfg)
    ptr = 0
    if mode == "latest":
        state.apply_frame(ordered)
        ptr = len(ev_ts)

    rows: list[dict] = []
    feat_rows: list[list[float]] = []
    for row in req_df.itertuples(index=False):
        if mode == "pit":
            while ptr < len(ev_ts) and ev_ts[ptr] < row.ts:
                state.apply(ev_user[ptr], ev_item[ptr], int(ev_ts[ptr]), int(ev_click[ptr]))
                ptr += 1
        span = slices[row.request_id]
        start, end = span
        rt_ctx = state.request_context(row.user_id, int(row.ts)) if realtime else None
        for k in range(start, end):
            iid = item_np[k]
            rec = {
                "request_id": row.request_id,
                "user_id": row.user_id,
                "item_id": iid,
                "ts": int(row.ts),
                "is_rand": int(row.is_rand),
                "label": int(click_np[k]),
                "hate": int(hate_np[k]),
            }
            vec = state.vector(
                row.user_id,
                iid,
                int(row.ts),
                pos=k - start,
                is_rand=bool(row.is_rand),
                realtime=realtime,
                rt_ctx=rt_ctx,
            )
            rows.append(rec)
            feat_rows.append([vec[c] for c in FEATURE_COLUMNS])
    if not rows:
        return pd.DataFrame(columns=META_COLUMNS + FEATURE_COLUMNS)
    meta = pd.DataFrame(rows, columns=META_COLUMNS)
    feats = pd.DataFrame(np.asarray(feat_rows, dtype=np.float32), columns=FEATURE_COLUMNS)
    return pd.concat([meta, feats], axis=1)


def samples_from_dataset(
    ds: Dataset,
    requests: list[Request],
    cfg: FeatureConfig | None = None,
    realtime: bool = True,
    mode: str = "pit",
) -> pd.DataFrame:
    return build_samples(ds.interactions, ds.items, requests, cfg=cfg, realtime=realtime, mode=mode)


def asof_join(
    events: pd.DataFrame,
    features: pd.DataFrame,
    event_ts_col: str = "ts",
    feature_ts_col: str = "created_timestamp",
) -> pd.DataFrame:
    """Attach the newest feature row whose created_timestamp <= event timestamp."""
    con = duckdb.connect()
    con.register("events", events)
    con.register("features", features)
    q = f"""
        SELECT e.*, f.*
        FROM events e
        ASOF LEFT JOIN features f
          ON e.user_id = f.user_id
         AND e.{event_ts_col} >= f.{feature_ts_col}
    """
    try:
        return con.execute(q).df()
    finally:
        con.close()


def audit_violations(features: pd.DataFrame, ts_col: str = "created_timestamp") -> int:
    """Rows whose feature timestamp is ahead of the request they are attached to."""
    if features.empty or ts_col not in features.columns:
        return 0
    return int((features[ts_col] > features["ts"]).sum())


def audit_report(path: Path) -> dict:
    """Re-run the ASOF audit on a materialised snapshot parquet."""
    df = pd.read_parquet(path)
    return {
        "rows": int(len(df)),
        "future_rows": audit_violations(df) if "created_timestamp" in df.columns else 0,
        "duplicate_keys": int(df.duplicated(["request_id", "item_id"]).sum()) if "request_id" in df else 0,
    }
