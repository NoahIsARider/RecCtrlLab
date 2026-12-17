"""The three metrics this project exists for: L_effect, Sweep(T), CDR (DESIGN.md §8.3).

All three are defined against the replay's own counterfactual (`cf_shown`), which
is the ranking the same pipeline would have produced with the control layer
switched off. That keeps suppression attributable instead of mixing it with the
ordinary top-k cutoff.

Honesty notes that the report repeats verbatim:
  * L_effect is right-censored whenever the target set never re-enters the pool;
    censoring rate is reported, never imputed away;
  * CDR is a proxy. CDR_content is a similarity/behaviour proxy, CDR_experience
    is a counterfactual estimate from random-exposure slots.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from metrics.offline import wilson_interval

CONTROL_REASONS = {"blacklist", "demote", "delta"}


def _suppressed_mask(slots: pd.DataFrame) -> pd.Series:
    return (slots["cf_shown"] == 1) & (slots["shown"] == 0) & slots["reason"].isin(CONTROL_REASONS)


def sweep(slots: pd.DataFrame, feedback: pd.DataFrame, requests: pd.DataFrame, T: int) -> dict:
    if feedback.empty:
        return {"direct": 0, "diffuse": 0, "total": 0, "per_event": [], "n_events": 0}
    by_user = {u: g.sort_values("ts") for u, g in requests.groupby("user_id", sort=False)}
    sup = slots[_suppressed_mask(slots)]
    per_event = []
    for fb in feedback.itertuples(index=False):
        reqs = by_user.get(fb.user_id)
        if reqs is None:
            continue
        window = reqs[reqs["ts"] > fb.t0].head(T)
        ids = set(window["request_id"])
        sub = sup[sup["request_id"].isin(ids)]
        direct = int((sub["item_id"] == fb.item_id).sum())
        diffuse = int((sub["item_id"] != fb.item_id).sum())
        per_event.append({"user_id": fb.user_id, "t0": int(fb.t0), "direct": direct, "diffuse": diffuse})
    total_direct = sum(e["direct"] for e in per_event)
    total_diffuse = sum(e["diffuse"] for e in per_event)
    return {
        "direct": total_direct,
        "diffuse": total_diffuse,
        "total": total_direct + total_diffuse,
        "per_event": per_event,
        "n_events": len(per_event),
        "mean_total": (total_direct + total_diffuse) / len(per_event) if per_event else 0.0,
    }


def _target_sets(feedback: pd.DataFrame) -> dict[int, set[str]]:
    out: dict[int, set[str]] = {}
    for i, fb in enumerate(feedback.itertuples(index=False)):
        ids = {fb.item_id}
        raw = getattr(fb, "neighbor_ids", "") or ""
        if isinstance(raw, str) and raw:
            ids |= {x for x in raw.split(",") if x}
        out[i] = ids
    return out


def l_effect(
    slots: pd.DataFrame,
    requests: pd.DataFrame,
    feedback: pd.DataFrame,
    W: int = 3,
    delta: float = 0.5,
    T_max: int = 60,
    baseline_window: int = 50,
) -> dict:
    if feedback.empty:
        return {
            "median_lag": None,
            "median_lag_ms": None,
            "censored": 0,
            "censoring_rate": 0.0,
            "n_events": 0,
            "rows": [],
        }

    shown = slots[slots["shown"] == 1].groupby("request_id")["item_id"].apply(set).to_dict()
    sup_slots = slots[_suppressed_mask(slots)]
    sup_map = sup_slots.groupby("request_id")["item_id"].apply(set).to_dict()
    by_user = {u: g.sort_values("ts") for u, g in requests.groupby("user_id", sort=False)}
    targets = _target_sets(feedback)

    rows = []
    for i, fb in enumerate(feedback.itertuples(index=False)):
        reqs = by_user.get(fb.user_id)
        if reqs is None or len(reqs) == 0:
            continue
        target = targets[i]
        prior = reqs[reqs["ts"] < fb.t0].tail(baseline_window)
        if len(prior) == 0:
            rows.append({"lag": None, "reason": "no_prior", "user_id": fb.user_id, "t0": int(fb.t0)})
            continue
        base_hits = [len(shown.get(rid, set()) & target) > 0 for rid in prior["request_id"]]
        baseline = float(np.mean(base_hits))
        if baseline <= 0:
            rows.append({"lag": None, "reason": "target_never_exposed", "user_id": fb.user_id, "t0": int(fb.t0)})
            continue
        post = reqs[reqs["ts"] > fb.t0].head(T_max)
        if len(post) < W:
            rows.append({"lag": None, "reason": "too_few_post_requests", "user_id": fb.user_id, "t0": int(fb.t0)})
            continue
        post_hits = np.array([len(shown.get(rid, set()) & target) > 0 for rid in post["request_id"]], dtype=float)
        post_sup = np.array([len(sup_map.get(rid, set()) & target) for rid in post["request_id"]], dtype=float)
        if post_sup.sum() <= 0:
            rows.append(
                {
                    "lag": None,
                    "reason": "not_suppressed",
                    "user_id": fb.user_id,
                    "t0": int(fb.t0),
                    "baseline_rate": baseline,
                    "target_size": len(target),
                }
            )
            continue
        threshold = (1.0 - delta) * baseline
        lag = None
        lag_ms = None
        for start in range(len(post_hits) - W + 1):
            # both conditions are required: the exposure has to fall, and the fall
            # has to be attributable to the control plane, otherwise a feed that
            # simply moved on would be miscounted as a 0-request effect latency.
            if post_hits[start : start + W].mean() <= threshold and post_sup[start : start + W].sum() > 0:
                lag = start
                lag_ms = int(post["ts"].iloc[start] - fb.t0)
                break
        rows.append(
            {
                "lag": lag,
                "lag_ms": lag_ms,
                "reason": "measured" if lag is not None else "not_within_window",
                "user_id": fb.user_id,
                "t0": int(fb.t0),
                "baseline_rate": baseline,
                "target_size": len(target),
            }
        )

    measured = [r for r in rows if r.get("lag") is not None]
    return {
        "median_lag": float(np.median([r["lag"] for r in measured])) if measured else None,
        "median_lag_ms": float(np.median([r["lag_ms"] for r in measured])) if measured else None,
        "censored": len(rows) - len(measured),
        "n_events": len(rows),
        "censoring_rate": (len(rows) - len(measured)) / len(rows) if rows else 0.0,
        "lags": [r["lag"] for r in measured],
        "rows": rows,
        "W": W,
        "delta": delta,
    }


def cdr(slots: pd.DataFrame, feedback: pd.DataFrame, theta: float) -> dict:
    """Proxy definitions -- never call this a complaint rate."""
    sup = slots[_suppressed_mask(slots)]
    if sup.empty:
        return {
            "content": 0.0,
            "content_n": 0,
            "content_ci": (0.0, 0.0),
            "content_strict": 0.0,
            "experience_loss": 0.0,
            "n_suppressed": 0,
            "n_seed_items": 0,
        }
    seeds = set(feedback["item_id"]) if not feedback.empty else set()
    innocent = sup[~sup["item_id"].isin(seeds) & (sup["label_hate"] == 0)]
    n_sup = len(sup)
    n_inn = len(innocent)
    lo, hi = wilson_interval(n_inn, n_sup)

    # strict variant required by the literal spec formula: similarity below theta
    strict = sup[(sup["demote_w"] > 0) & (sup["demote_w"] < theta)]
    content = n_inn / n_sup if n_sup else 0.0

    logged = slots[slots["logged"] == 1]
    sup_logged = logged[(logged["cf_shown"] == 1) & (logged["shown"] == 0) & logged["reason"].isin(CONTROL_REASONS)]
    kept = logged[logged["shown"] == 1]
    rate_sup = float(sup_logged["label_click"].mean()) if len(sup_logged) else 0.0
    rate_keep = float(kept["label_click"].mean()) if len(kept) else 0.0
    loss = 0.0 if rate_keep <= 0 else max(0.0, 1.0 - rate_sup / rate_keep)

    rand = slots[slots["is_rand"] == 1]
    rand_sup = rand[(rand["cf_shown"] == 1) & (rand["shown"] == 0) & rand["reason"].isin(CONTROL_REASONS)]
    rand_keep = rand[rand["shown"] == 1]
    r_sup = float(rand_sup["label_click"].mean()) if len(rand_sup) else 0.0
    r_keep = float(rand_keep["label_click"].mean()) if len(rand_keep) else 0.0
    rand_loss = 0.0 if r_keep <= 0 else max(0.0, 1.0 - r_sup / r_keep)

    return {
        "content": content,
        "content_n": n_inn,
        "content_ci": (lo, hi),
        "content_strict": (len(strict) / n_sup) if n_sup else 0.0,
        "experience_loss": loss,
        "experience_loss_random": rand_loss,
        "n_suppressed": n_sup,
        "n_suppressed_logged": int(len(sup_logged)),
        "click_rate_suppressed": rate_sup,
        "click_rate_kept": rate_keep,
        "click_rate_suppressed_random": r_sup,
        "click_rate_kept_random": r_keep,
        "n_seed_items": len(seeds),
        "sim_p50": float(sup["demote_w"].median()) if len(sup) else 0.0,
        "sim_p90": float(sup["demote_w"].quantile(0.9)) if len(sup) else 0.0,
    }


def reason_breakdown(slots: pd.DataFrame) -> dict[str, int]:
    sup = slots[_suppressed_mask(slots)]
    return {str(k): int(v) for k, v in sup["reason"].value_counts().items()}
