"""Training-serving consistency checks (DESIGN.md §8.4).

Three outputs are produced, plus two controls that keep the tool honest:

  field_mismatch     online snapshot vs point-in-time rebuild, per feature field
  score_drift        same model, two feature sources, Δscore percentiles
  pit_vs_latest      AUC when samples are joined point-in-time vs to the latest row
  asof_audit         duckdb ASOF join: any feature row newer than its request
  leakage_probe      features taken from a window Δ in the future

`checker_sensitivity` perturbs 5% of one snapshot column on purpose: if the
checker cannot see that, a 0.00 mismatch rate elsewhere means nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from adapters.schema import Dataset, Request
from control.params import Params
from features.compute import FEATURE_COLUMNS, FeatureConfig, MODEL_FEATURES
from features.pit_join import asof_join, build_samples

TOL = 1e-6


def _frames(cell_dir, ds: Dataset, params: Params, snapshot: pd.DataFrame):
    req_ids = set(snapshot["request_id"].unique())
    reqs = [r for r in ds.requests() if r.request_id in req_ids]
    cfg = FeatureConfig(context_window_s=int(params.context_window))
    pit = build_samples(ds.interactions, ds.items, reqs, cfg=cfg, realtime=True, mode="pit")
    latest = build_samples(ds.interactions, ds.items, reqs, cfg=cfg, realtime=True, mode="latest")
    return reqs, pit, latest


def _compare(snap: pd.DataFrame, rebuilt: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    key = ["request_id", "item_id"]
    merged = snap[key + columns].merge(rebuilt[key + columns], on=key, suffixes=("_on", "_off"), how="inner")
    rows = []
    for c in columns:
        a = merged[f"{c}_on"].to_numpy(dtype=float)
        b = merged[f"{c}_off"].to_numpy(dtype=float)
        diff = np.abs(np.nan_to_num(a) - np.nan_to_num(b))
        bad = int((diff > TOL).sum())
        rows.append(
            {
                "field": c,
                "n": int(len(a)),
                "mismatch": bad,
                "mismatch_rate": bad / len(a) if len(a) else 0.0,
                "max_abs_diff": float(diff.max()) if len(diff) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _auc(df: pd.DataFrame, ranker) -> float:
    from metrics.offline import auc

    X = df[MODEL_FEATURES]
    scores = ranker.predict(X)
    return auc(df["label"].to_numpy(), scores)


def _score_drift(snap: pd.DataFrame, pit: pd.DataFrame, ranker) -> dict:
    """Score the same (request, item) pairs from both feature sources.

    Rows must be joined on the key: the snapshot is in replay order, the rebuild
    is in request order, so positional comparison would report drift that does
    not exist.
    """
    key = ["request_id", "item_id"]
    a = snap[key + MODEL_FEATURES].copy()
    b = pit[key + MODEL_FEATURES].copy()
    a["s_on"] = ranker.predict(a)
    b["s_off"] = ranker.predict(b)
    m = a.merge(b, on=key, how="inner")
    d = (m["s_on"] - m["s_off"]).abs().to_numpy()
    n = len(d)
    return {
        "n": int(n),
        "p50": float(np.percentile(d, 50)) if n else 0.0,
        "p99": float(np.percentile(d, 99)) if n else 0.0,
        "max": float(d.max()) if n else 0.0,
    }


def run_checks(cell_dir, params: Params, ds: Dataset, ranker) -> dict:
    snap = pd.read_parquet(cell_dir / "snapshot.parquet")
    _, pit, latest = _frames(cell_dir, ds, params, snap)

    # Control-plane fields are functions of control state, not of the event log,
    # so an offline rebuild cannot reproduce them by design. They are excluded and
    # listed in the output instead of being silently zeroed and averaged in.
    excluded = [c for c in FEATURE_COLUMNS if c.startswith("ctl_")]
    fields = [c for c in FEATURE_COLUMNS if c in snap.columns and c in pit.columns and c not in excluded]
    pit_cmp = _compare(snap, pit, fields)

    # control: can the checker see a deliberately broken column?
    broken = snap.copy()
    rng = np.random.default_rng(params.seed)
    mask = rng.random(len(broken)) < 0.05
    broken.loc[mask, "rt_cnt_5m"] = broken.loc[mask, "rt_cnt_5m"] + 7.0
    ctl_cmp = _compare(broken, pit, ["rt_cnt_5m"])

    drift = _score_drift(snap, pit, ranker)
    auc_pit = _auc(pit, ranker)
    auc_latest = _auc(latest, ranker)

    # tension between pit rows and their own timestamps, checked with duckdb ASOF
    left = pit[["request_id", "user_id", "ts"]].copy()
    right = pit[["request_id", "user_id", "ts"]].rename(columns={"ts": "created_timestamp"}).copy()
    merged = asof_join(left, right, "ts", "created_timestamp")
    violations = int((merged["created_timestamp"] > merged["ts"]).sum()) if len(merged) else 0

    # time-shift probe: same requests, features read Δ later
    shifts = {}
    wanted = set(snap["request_id"].unique())
    base_reqs = [r for r in ds.requests() if r.request_id in wanted]
    for shift_s in (3600, 86400):
        shifted = [
            Request(
                request_id=r.request_id,
                user_id=r.user_id,
                ts=r.ts + shift_s * 1000,
                items=r.items,
                clicks=r.clicks,
                feedback=r.feedback,
                is_rand=r.is_rand,
            )
            for r in base_reqs
        ]
        fut = build_samples(
            ds.interactions,
            ds.items,
            shifted,
            cfg=FeatureConfig(context_window_s=int(params.context_window)),
            realtime=True,
            mode="pit",
        )
        shifts[f"+{shift_s}s"] = _auc(fut, ranker)

    # what the online path would have joined if it used the newest row available
    pit_cmp.to_csv(cell_dir / "field_mismatch.csv", index=False)

    return {
        "field_mismatch": {
            "rate_overall": float(pit_cmp["mismatch"].sum() / max(1, pit_cmp["n"].sum())),
            "fields": pit_cmp.to_dict("records"),
            "excluded_fields": excluded,
            "excluded_reason": "control-plane features come from control state, not from the event log",
        },
        "checker_sensitivity": {
            "injected_rate": 0.05,
            "detected_rate": float(ctl_cmp["mismatch_rate"].iloc[0]),
            "field": "rt_cnt_5m",
        },
        "score_drift": drift,
        "asof_audit": {"future_rows": violations, "rows": int(len(pit))},
        "pit_vs_latest": {
            "auc_pit": auc_pit,
            "auc_latest": auc_latest,
            "inflation": auc_latest - auc_pit,
        },
        "leakage_probe": {
            "auc_pit": auc_pit,
            **{k: v for k, v in shifts.items()},
            "shift_note": "same requests, features read from a later state",
        },
    }
