"""The single feature implementation (NFR-07).

Online serving, offline sample generation and replay all import from here. There
is deliberately no second copy of this logic anywhere in the repo; if you need a
field, add it here and every path picks it up.

Two rules that the tests enforce:
  * every feature is computed from state whose `ts` is <= the request ts;
  * the control-plane group is logged but never fed to the model (it would leak
    the intervention into the score and make E2 uninterpretable).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from adapters.schema import ItemTable

EMB_DIMS = 8

USER_LT = [
    "u_events",
    "u_clicks",
    "u_ctr",
    "u_cat_events",
    "u_cat_ctr",
]
USER_RT = [
    "rt_cat_cnt_5m",
    "rt_cnt_5m",
    "rt_seen_item",
    "rt_since_last_s",
]
ITEM_FEATS = ["i_events", "i_clicks", "i_ctr", "i_pop_log"] + [f"i_emb_{k}" for k in range(EMB_DIMS)]
CTX_FEATS = ["ctx_hour", "ctx_pos", "ctx_is_rand"]
CONTROL_FEATS = ["ctl_blk_hit", "ctl_demote_weight", "ctl_delta_strength"]

FEATURE_COLUMNS = USER_LT + USER_RT + ITEM_FEATS + CTX_FEATS + CONTROL_FEATS
MODEL_FEATURES = USER_LT + USER_RT + ITEM_FEATS + CTX_FEATS


@dataclass
class FeatureConfig:
    context_window_s: int = 300
    max_recent: int = 30
    emb_dims: int = EMB_DIMS


@dataclass
class FeatureState:
    """Mutable, time-ordered counters. Feed events in timestamp order, always."""

    items: ItemTable
    cfg: FeatureConfig = field(default_factory=FeatureConfig)
    u_events: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    u_clicks: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    i_events: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    i_clicks: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    cat_events: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    cat_clicks: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    recent: dict[str, deque] = field(default_factory=lambda: defaultdict(deque))
    last_ts: dict[str, int] = field(default_factory=dict)

    # ---- ingestion -------------------------------------------------------
    def apply(self, user_id: str, item_id: str, ts: int, clicked: int, category: str | None = None) -> None:
        cat = category if category is not None else self.items.category_of(item_id)
        self.u_events[user_id] += 1
        self.i_events[item_id] += 1
        self.cat_events[(user_id, cat)] += 1
        if clicked:
            self.u_clicks[user_id] += 1
            self.i_clicks[item_id] += 1
            self.cat_clicks[(user_id, cat)] += 1
        dq = self.recent[user_id]
        dq.append((ts, item_id, cat, int(clicked)))
        if len(dq) > self.cfg.max_recent * 4:
            self._prune(user_id, ts)
        self.last_ts[user_id] = ts

    def apply_frame(self, df: pd.DataFrame, upto_ts: int | None = None) -> int:
        """Apply an interaction frame in order; returns how many rows were used."""
        if df.empty:
            return 0
        ordered = df.sort_values("ts", kind="mergesort")
        n = 0
        for row in ordered.itertuples(index=False):
            if upto_ts is not None and row.ts > upto_ts:
                break
            self.apply(row.user_id, row.item_id, int(row.ts), int(row.is_click))
            n += 1
        return n

    def _prune(self, user_id: str, now_ts: int) -> None:
        dq = self.recent[user_id]
        horizon = now_ts - self.cfg.context_window_s * 1000
        while dq and dq[0][0] < horizon:
            dq.popleft()

    def request_context(self, user_id: str, now_ts: int) -> dict:
        """Per-request aggregates, computed once instead of once per candidate."""
        self._prune(user_id, now_ts)
        window = now_ts - self.cfg.context_window_s * 1000
        dq = self.recent.get(user_id, ())
        cat_counts: dict[str, int] = {}
        seen: set[str] = set()
        cnt = 0
        for ts, iid, cat, _ in dq:
            if ts < window:
                continue
            cnt += 1
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            seen.add(iid)
        last = self.last_ts.get(user_id)
        return {
            "cnt": cnt,
            "cat_counts": cat_counts,
            "seen": seen,
            "since_last_s": float(min((now_ts - last) / 1000.0, 86400.0)) if last else 0.0,
        }

    # ---- serving ---------------------------------------------------------
    def vector(
        self,
        user_id: str,
        item_id: str,
        now_ts: int,
        pos: int = 0,
        is_rand: bool = False,
        realtime: bool = True,
        control: dict | None = None,
        rt_ctx: dict | None = None,
    ) -> dict[str, float]:
        cat = self.items.category_of(item_id)
        ue = self.u_events.get(user_id, 0)
        uc = self.u_clicks.get(user_id, 0)
        ie = self.i_events.get(item_id, 0)
        ic = self.i_clicks.get(item_id, 0)
        ce = self.cat_events.get((user_id, cat), 0)
        cc = self.cat_clicks.get((user_id, cat), 0)
        idx = self.items.index_of(item_id)
        pop = float(self.items.popularity[idx]) if idx is not None else 0.0

        row: dict[str, float] = {
            "u_events": float(ue),
            "u_clicks": float(uc),
            "u_ctr": uc / ue if ue else 0.0,
            "u_cat_events": float(ce),
            "u_cat_ctr": cc / ce if ce else 0.0,
            "i_events": float(ie),
            "i_clicks": float(ic),
            "i_ctr": ic / ie if ie else 0.0,
            "i_pop_log": float(np.log1p(pop)),
            "ctx_hour": float((now_ts // 3_600_000) % 24),
            "ctx_pos": float(pos),
            "ctx_is_rand": 1.0 if is_rand else 0.0,
        }
        emb = self.items.embedding(item_id)
        for k in range(EMB_DIMS):
            row[f"i_emb_{k}"] = float(emb[k]) if emb is not None else 0.0

        if realtime:
            ctx = rt_ctx if rt_ctx is not None else self.request_context(user_id, now_ts)
            row["rt_cat_cnt_5m"] = float(ctx["cat_counts"].get(cat, 0))
            row["rt_cnt_5m"] = float(ctx["cnt"])
            row["rt_seen_item"] = 1.0 if item_id in ctx["seen"] else 0.0
            row["rt_since_last_s"] = float(ctx["since_last_s"])
        else:
            row["rt_cat_cnt_5m"] = 0.0
            row["rt_cnt_5m"] = 0.0
            row["rt_seen_item"] = 0.0
            row["rt_since_last_s"] = 0.0

        ctl = control or {}
        row["ctl_blk_hit"] = float(ctl.get("blk_hit", 0.0))
        row["ctl_demote_weight"] = float(ctl.get("demote_weight", 0.0))
        row["ctl_delta_strength"] = float(ctl.get("delta_strength", 0.0))
        return row


def feature_frame(
    state: FeatureState,
    user_id: str,
    candidates: Iterable[str],
    now_ts: int,
    is_rand: bool = False,
    realtime: bool = True,
    control_of: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """One row per candidate, columns in FEATURE_COLUMNS order."""
    rows = []
    control_of = control_of or {}
    rt_ctx = state.request_context(user_id, now_ts) if realtime else None
    for pos, item_id in enumerate(candidates):
        rows.append(
            state.vector(
                user_id,
                item_id,
                now_ts,
                pos=pos,
                is_rand=is_rand,
                realtime=realtime,
                control=control_of.get(item_id),
                rt_ctx=rt_ctx,
            )
        )
    # Building a DataFrame straight from a list of dicts costs ~3ms per request
    # in pandas 3; going through a dense array costs microseconds and keeps the
    # float32 dtype the booster wants.
    if not rows:
        return pd.DataFrame(np.zeros((0, len(FEATURE_COLUMNS)), dtype=np.float32), columns=FEATURE_COLUMNS)
    mat = np.array([[r[c] for c in FEATURE_COLUMNS] for r in rows], dtype=np.float32)
    return pd.DataFrame(mat, columns=FEATURE_COLUMNS)


def version_tag(columns: list[str] | None = None) -> str:
    """Stable feature-set version so every exposure can be attributed."""
    import hashlib

    payload = ",".join(columns or FEATURE_COLUMNS) + f"|emb{EMB_DIMS}"
    return "feat-" + hashlib.sha1(payload.encode()).hexdigest()[:8]
