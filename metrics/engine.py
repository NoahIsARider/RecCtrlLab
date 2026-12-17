"""Metric engine: one function that turns a replay output into a metrics dict.

Everything that later appears in the report is produced here, from artefacts that
are written to disk. `metrics/recompute.py` re-runs this function on those
artefacts and asserts equality, which is the only reason to trust the numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from control.params import Params
from metrics import control as ctl
from metrics import offline, online


def _ndcg_rank(slots: pd.DataFrame, k: int) -> float:
    """NDCG over the full candidate ranking (scores for every pool item)."""
    cand = slots.dropna(subset=["score"])
    if cand.empty:
        return float("nan")
    vals = []
    for _, g in cand.groupby("request_id", sort=False):
        if g["label_click"].sum() == 0:
            continue
        vals.append(offline.ndcg_at_k(g["label_click"].to_numpy(), g["score"].to_numpy(), k))
    return float(np.mean(vals)) if vals else float("nan")


def _ndcg_shown(slots: pd.DataFrame, k: int) -> float:
    shown = slots[slots["shown"] == 1].sort_values(["request_id", "rank"], kind="mergesort")
    if shown.empty:
        return float("nan")
    vals = []
    for _, g in shown.groupby("request_id", sort=False):
        if g["label_click"].sum() == 0:
            continue
        vals.append(offline.ndcg_at_k(g["label_click"].to_numpy(), -np.arange(len(g), dtype=float), k))
    return float(np.mean(vals)) if vals else float("nan")


def offline_block(output, params: Params) -> dict[str, Any]:
    cand = output.slots[["request_id", "user_id", "label_click", "score"]].rename(
        columns={"label_click": "label"}
    )
    cand = cand.dropna(subset=["score"])
    k = 10
    probs = np.clip(cand["score"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    return {
        "auc": offline.auc(cand["label"].to_numpy(), cand["score"].to_numpy()),
        "gauc": offline.gauc(cand),
        "ndcg_rank@10": _ndcg_rank(output.slots, k),
        "ndcg_shown@10": _ndcg_shown(output.slots, k),
        "logloss": offline.logloss(probs, cand["label"].to_numpy()),
        "ece": offline.ece(probs, cand["label"].to_numpy()),
        "n_scored_rows": int(len(cand)),
        "n_requests": int(output.requests["request_id"].nunique()) if len(output.requests) else 0,
        "n_positives": int(cand["label"].sum()),
        "positive_rate": float(cand["label"].mean()) if len(cand) else 0.0,
        "served_click_through": float(
            output.requests["n_clicked_shown"].sum() / max(1, output.requests["n_shown"].sum())
        )
        if len(output.requests)
        else 0.0,
        "logged_click_through": float(
            output.requests["n_clicked_logged"].sum() / max(1, output.requests["n_logged"].sum())
        )
        if len(output.requests)
        else 0.0,
    }


def engine_block(output, params: Params, wall_seconds: float = 0.0) -> dict[str, Any]:
    lat = online.latency_table(output.requests)
    lat["control_write"] = {
        "p50": float(np.percentile(output.feedback["control_latency_ms"], 50)) if len(output.feedback) else 0.0,
        "p99": float(np.percentile(output.feedback["control_latency_ms"], 99)) if len(output.feedback) else 0.0,
        "n": int(len(output.feedback)),
    }
    return {
        "latency": lat,
        "throughput": online.throughput(len(output.requests), wall_seconds),
        "span": online.simulated_span(output.requests),
        "dispatch": online.dispatch_table(output.dispatch),
        "late_dropped": int(output.meta.get("late_dropped", 0)),
        "n_retrains": int(output.meta.get("n_retrains", 0)),
    }


def control_block(output, params: Params) -> dict[str, Any]:
    sw = ctl.sweep(output.slots, output.feedback, output.requests, params.T)
    lag = ctl.l_effect(
        output.slots,
        output.requests,
        output.feedback,
        W=params.W,
        delta=params.delta,
        T_max=params.T_max,
        baseline_window=params.baseline_window,
    )
    damage = ctl.cdr(output.slots, output.feedback, params.diff_theta)
    lag.pop("rows", None)
    sw.pop("per_event", None)
    return {
        "sweep": sw,
        "l_effect": lag,
        "cdr": damage,
        "reasons": ctl.reason_breakdown(output.slots),
        "params": {
            "W": params.W,
            "delta": params.delta,
            "T": params.T,
            "T_max": params.T_max,
            "blk_ttl": params.blk_ttl,
            "demote_ttl": params.demote_ttl,
            "diff_topk": params.diff_topk,
            "diff_theta": params.diff_theta,
            "penalty_lambda": params.penalty_lambda,
        },
    }


def summarize(output, params: Params, wall_seconds: float = 0.0, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {
        "exp_id": output.exp_id,
        "adapter": params.adapter,
        "seed": params.seed,
        "params_digest": params.digest(),
        "mechanisms": params.mechanisms.as_dict(),
        "offline": offline_block(output, params),
        "engine": engine_block(output, params, wall_seconds),
        "control": control_block(output, params),
        "meta": output.meta,
    }
    if extra:
        out.update(extra)
    return out


def write_run(
    run_dir: Path,
    output,
    params: Params,
    metrics: dict[str, Any],
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    params.dump(run_dir / "params.json")
    output.requests.to_parquet(run_dir / "requests.parquet", index=False)
    output.slots.to_parquet(run_dir / "slots.parquet", index=False)
    if len(output.feedback):
        output.feedback.to_parquet(run_dir / "feedback.parquet", index=False)
    if len(output.dispatch):
        output.dispatch.to_parquet(run_dir / "dispatch.parquet", index=False)
    if len(output.snapshot):
        output.snapshot.to_parquet(run_dir / "snapshot.parquet", index=False)
    if len(output.instructions):
        output.instructions.to_parquet(run_dir / "instructions.parquet", index=False)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    return run_dir
