"""Engineering metrics. Percentiles, never means (DESIGN.md §8.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

STAGES = ("recall_ms", "feature_ms", "rank_ms", "rerank_ms", "control_ms", "total_ms")


def pct(values, q: float) -> float:
    arr = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))], dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.percentile(arr, q))


def latency_table(requests: pd.DataFrame, stages: tuple[str, ...] = STAGES) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for stage in stages:
        col = f"t_{stage}"
        if col not in requests.columns:
            continue
        vals = requests[col].to_numpy()
        out[stage] = {
            "p50": pct(vals, 50),
            "p95": pct(vals, 95),
            "p99": pct(vals, 99),
            "mean": float(np.nanmean(vals)) if len(vals) else 0.0,
            "n": int(len(vals)),
        }
    return out


def throughput(n_requests: int, wall_seconds: float) -> dict[str, float]:
    if wall_seconds <= 0:
        return {"requests_per_s": 0.0, "wall_s": 0.0}
    return {"requests_per_s": n_requests / wall_seconds, "wall_s": wall_seconds}


def simulated_span(requests: pd.DataFrame) -> dict[str, float]:
    if requests.empty:
        return {"span_days": 0.0, "requests": 0}
    span_ms = float(requests["ts"].max() - requests["ts"].min())
    return {"span_days": span_ms / 86_400_000.0, "requests": int(len(requests))}


def dispatch_table(dispatch: pd.DataFrame) -> dict[str, float]:
    if dispatch is None or dispatch.empty:
        return {"count": 0, "p50_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    delays = dispatch["delay_ms"].to_numpy(dtype=np.float64)
    return {
        "count": int(len(delays)),
        "p50_ms": pct(delays, 50),
        "p99_ms": pct(delays, 99),
        "max_ms": float(delays.max()),
        "by_trigger": dispatch.groupby("trigger")["delay_ms"].count().to_dict(),
    }
