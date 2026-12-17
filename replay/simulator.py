"""Closed-loop log replay.

Protocol (documented because every number in the report depends on it):

* the candidate pool for request r is the logged page of r plus a deterministic
  set of popularity-sampled distractors, so the system has to *choose* which
  slots to fill instead of being handed the answer;
* labels come only from the log, and unlabelled distractors count as zeros,
  which biases NDCG against the system rather than for it;
* the replayed system's own output replaces the logged page for everything
  downstream (control state, snapshot, retraining), so feedback timing is real;
* time-ordered, seed-fixed, no shuffling anywhere.

This is a replay of historical logs, not an A/B test. See DESIGN.md §13.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from adapters.schema import Dataset, Request, time_split
from bus.consumer import FeedbackConsumer
from control.diffusion import NeighborIndex
from control.params import Params
from control.state import ControlState
from control.store import LocalKV
from features.compute import FeatureConfig, FeatureState
from features.pit_join import samples_from_dataset
from serving.ranker import Ranker
from serving.recall import Recaller
from serving.service import Recommender

SLOT_COLUMNS = [
    "request_id",
    "user_id",
    "ts",
    "item_id",
    "in_pool",
    "logged",
    "shown",
    "cf_shown",
    "rank",
    "score",
    "reason",
    "label_click",
    "label_hate",
    "is_rand",
    "category",
    "demote_w",
    "delta_s",
    "blk_hit",
]


@dataclass
class ReplayOutput:
    exp_id: str
    requests: pd.DataFrame
    slots: pd.DataFrame
    feedback: pd.DataFrame
    dispatch: pd.DataFrame
    snapshot: pd.DataFrame
    instructions: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)


def build_pools(
    dataset: Dataset,
    requests: list[Request],
    n_distractors: int = 12,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Logged page + deterministic popularity distractors."""
    items = dataset.items
    pop = np.asarray(items.popularity, dtype=np.float64) + 1.0
    cdf = np.cumsum((pop**0.7) / (pop**0.7).sum())
    pools: dict[str, list[str]] = {}
    for req in requests:
        h = int(hashlib.sha1(f"{seed}:{req.request_id}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(h)
        logged = set(req.items)
        picks: list[str] = []
        guard = 0
        while len(picks) < n_distractors and guard < n_distractors * 20:
            guard += 1
            idx = int(np.searchsorted(cdf, rng.random()))
            idx = min(idx, len(items) - 1)
            iid = items.item_ids[idx]
            if iid in logged or iid in picks:
                continue
            picks.append(iid)
        pools[req.request_id] = list(req.items) + picks
    return pools


def train_initial_ranker(
    dataset: Dataset,
    params: Params,
    train_requests: list[Request],
    realtime: bool = True,
) -> Ranker:
    samples = samples_from_dataset(
        dataset,
        train_requests,
        cfg=FeatureConfig(context_window_s=int(params.context_window)),
        realtime=realtime,
    )
    ranker = Ranker(params, version="lgb-0001")
    ranker.fit(samples)
    return ranker


def simulate(
    dataset: Dataset,
    params: Params,
    *,
    exp_id: str,
    ranker: Ranker | None = None,
    collect_snapshot: bool = False,
    n_distractors: int = 12,
    emit_instructions: bool | None = None,
    retrain_rounds: int = 60,
    max_retrains: int = 8,
    need_recall: bool = False,
) -> ReplayOutput:
    from llm.parser import make_parser

    train_df, test_df = time_split(dataset.interactions, params.train_ratio)
    test_ids = set(test_df["request_id"].unique())
    train_ids = set(train_df["request_id"].unique())
    all_requests = dataset.requests()
    test_requests = sorted([r for r in all_requests if r.request_id in test_ids], key=lambda r: r.ts)
    if params.max_requests:
        test_requests = test_requests[: params.max_requests]
    train_requests = [r for r in all_requests if r.request_id in train_ids]

    if ranker is None:
        ranker = train_initial_ranker(dataset, params, train_requests)

    feat_state = FeatureState(
        items=dataset.items,
        cfg=FeatureConfig(context_window_s=int(params.context_window)),
    )
    feat_state.apply_frame(train_df)

    control = ControlState(
        params=params,
        store=LocalKV(),
        index=NeighborIndex(dataset.items, prefer_faiss=False),
    )
    consumer = FeedbackConsumer(control=control, params=params)
    recaller = Recaller(dataset.items, train_df) if need_recall else None
    rec = Recommender(dataset, params, control, feat_state, ranker, recaller)
    pools = build_pools(dataset, test_requests, n_distractors=n_distractors, seed=params.seed)
    parser = make_parser("rule", vocabulary=set(dataset.items.categories))
    emit_instructions = params.mechanisms.llm_delta if emit_instructions is None else emit_instructions

    slot_rows: list[dict[str, Any]] = []
    req_rows: list[dict[str, Any]] = []
    fb_rows: list[dict[str, Any]] = []
    ins_rows: list[dict[str, Any]] = []
    snap_frames: list[pd.DataFrame] = []
    train_buffer: list[pd.DataFrame] = []

    # E5 audit: an optional forward-time boundary. Requests at or after the
    # boundary are never used as retraining samples; their scores are the only
    # ones E5 reports as a strict out-of-sample holdout. Default keeps every
    # request trainable, so E0-E4 are byte-for-byte unchanged in behaviour.
    fraction = float(params.retrain_holdout_fraction)
    train_cut = int(len(test_requests) * fraction) if 0 < fraction < 1 else len(test_requests)
    holdout_start_ts = test_requests[train_cut].ts if train_cut < len(test_requests) else None
    audit_meta = {
        "retrain_label_mode": params.retrain_label_mode,
        "retrain_holdout_fraction": fraction,
        "n_train_replay_requests": train_cut,
        "n_holdout_requests": len(test_requests) - train_cut,
        "holdout_start_ts": holdout_start_ts,
        "shuffled_labels_applied": 0,
    }

    last_retrain = test_requests[0].ts if test_requests else 0
    n_retrains = 0
    model_ver_history: list[tuple[int, str]] = []

    for req_index, req in enumerate(test_requests):
        now = req.ts
        can_train_replay = req_index < train_cut
        consumer.tick(now)
        pool = pools[req.request_id]
        labels = {i: int(c) for i, c in zip(req.items, req.clicks)}
        hates = {i: int(f) for i, f in zip(req.items, req.feedback)}
        n_out = max(1, len(req.items))
        res = rec.recommend(
            user_id=req.user_id,
            now_ms=now,
            candidates=pool,
            is_rand=req.is_rand,
            n_out=n_out,
            filter_seen=False,
            exp_id=exp_id,
        )
        shown = set(res.items)
        cf = set(res.trace.cf_shown)
        rank_of = {iid: k for k, iid in enumerate(res.items)}
        frame_by_item = {iid: k for k, iid in enumerate(res.candidates)}

        for iid in pool:
            k = frame_by_item[iid]
            slot_rows.append(
                {
                    "request_id": req.request_id,
                    "user_id": req.user_id,
                    "ts": now,
                    "item_id": iid,
                    "in_pool": 1,
                    "logged": int(iid in labels),
                    "shown": int(iid in shown),
                    "cf_shown": int(iid in cf),
                    "rank": rank_of.get(iid, -1),
                    "score": float(res.raw_scores[k]) if k < len(res.raw_scores) else np.nan,
                    "reason": res.trace.suppressed_by_control.get(iid, "") if iid not in shown else "",
                    "label_click": labels.get(iid, 0),
                    "label_hate": hates.get(iid, 0),
                    "is_rand": int(req.is_rand),
                    "category": dataset.items.category_of(iid),
                    "demote_w": float(res.flags.get(iid, {}).get("demote_weight", 0.0)),
                    "delta_s": float(res.flags.get(iid, {}).get("delta_strength", 0.0)),
                    "blk_hit": float(res.flags.get(iid, {}).get("blk_hit", 0.0)),
                }
            )

        suppressed_ctrl = [i for i in cf if i not in shown]
        req_rows.append(
            {
                "request_id": req.request_id,
                "user_id": req.user_id,
                "ts": now,
                "is_rand": int(req.is_rand),
                "n_pool": len(pool),
                "n_logged": len(req.items),
                "n_shown": len(res.items),
                "n_suppressed_control": len(suppressed_ctrl),
                "n_clicked_logged": int(sum(req.clicks)),
                "n_clicked_shown": int(sum(labels.get(i, 0) for i in res.items)),
                "model_ver": res.versions["model_ver"],
                "delta_ver": res.versions["delta_ver"],
                **{f"t_{k}": v for k, v in res.timings.items()},
            }
        )

        # snapshot: features the ranker actually saw, plus the real log label.
        # The audit's shuffled labels never enter the snapshot: they are only
        # fed to the retrainer, so E3's consistency checks stay meaningful.
        label_values = [labels.get(c, 0) for c in res.candidates]
        frame_block = {
            "request_id": req.request_id,
            "user_id": req.user_id,
            "item_id": res.candidates,
            "ts": now,
            "label": label_values,
            **{c: res.frame[c].to_numpy() for c in res.frame.columns if c in res.frame},
        }
        if params.mechanisms.periodic_retrain and can_train_replay:
            train_frame = frame_block
            if params.retrain_label_mode == "shuffled":
                shuffled = np.random.default_rng(params.seed * 1_000_003 + req_index).permutation(label_values)
                train_frame = {**frame_block, "label": shuffled}
                audit_meta["shuffled_labels_applied"] += 1
            train_buffer.append(pd.DataFrame(train_frame))
        if collect_snapshot:
            raw = res.raw_scores or [float("nan")] * len(res.candidates)
            snap_frames.append(
                pd.DataFrame(
                    {
                        "request_id": req.request_id,
                        "user_id": req.user_id,
                        "item_id": res.candidates,
                        "ts": now,
                        "created_timestamp": now,
                        "score": raw,
                        "shown": [int(c in shown) for c in res.candidates],
                        "label_click": [labels.get(c, 0) for c in res.candidates],
                        **{c: res.frame[c].to_numpy() for c in res.frame.columns if c in res.frame},
                        "model_ver": res.versions["model_ver"],
                        "feat_ver": res.versions["feat_ver"],
                        "delta_ver": res.versions["delta_ver"],
                        "exp_id": exp_id,
                    }
                )
            )

        # replay the page's real behaviour into the feature state, stamped at the
        # page timestamp so that the offline point-in-time rebuild (which uses
        # `event_ts < request_ts`) sees exactly the same state the server did
        for iid in req.items:
            feat_state.apply(req.user_id, iid, now, labels.get(iid, 0))

        # explicit negative feedback enters the bus
        for iid in req.items:
            if not hates.get(iid, 0):
                continue
            from adapters.schema import Event

            ev = Event(
                event_id=f"{req.request_id}:{iid}:hate",
                event_time=now + 2,
                ingest_time=now + 2,
                user_id=req.user_id,
                item_id=iid,
                request_id=req.request_id,
                type="dislike",
                value=1.0,
                context={"category": dataset.items.category_of(iid)},
                exp_id=exp_id,
            )
            if params.dispatch_mode == "event":
                consumer.deliver_now(ev, now_ms=now + 2)
            else:
                consumer.enqueue(ev, now_ms=now + 2)
            if emit_instructions:
                cat = dataset.items.category_of(iid)
                text = f"stop recommending {cat}"
                delta = parser.parse(text, user_id=req.user_id, version=control.deltas.next_version(), ttl_s=params.delta_ttl)
                if delta.ops:
                    delta.parsed_at = now + 3
                    try:
                        control.apply_delta(delta)
                    except Exception as exc:  # conflict is expected sometimes; record it
                        ins_rows.append(
                            {
                                "ts": now,
                                "user_id": req.user_id,
                                "text": text,
                                "version": delta.version,
                                "status": f"conflict:{type(exc).__name__}",
                                "n_ops": len(delta.ops),
                                "latency_ms": 0.0,
                            }
                        )
                    else:
                        ins_rows.append(
                            {
                                "ts": now,
                                "user_id": req.user_id,
                                "text": text,
                                "version": delta.version,
                                "status": "applied",
                                "n_ops": len(delta.ops),
                                "latency_ms": 0.0,
                            }
                        )
            fb_rows.append(
                {
                    "request_id": req.request_id,
                    "user_id": req.user_id,
                    "item_id": iid,
                    "t0": now + 2,
                    "category": dataset.items.category_of(iid),
                    "event_id": ev.event_id,
                }
            )

        # periodic incremental retrain (not ODL -- see §13)
        if (
            params.mechanisms.periodic_retrain
            and can_train_replay
            and train_buffer
            and now - last_retrain >= params.retrain_every_s * 1000
            and n_retrains < max_retrains
        ):
            buf = pd.concat(train_buffer, ignore_index=True)
            if len(buf) > params.retrain_max_samples:
                buf = buf.tail(params.retrain_max_samples)
            new_ranker = Ranker(params, version=ranker.version)
            new_ranker.fit(buf, n_rounds=retrain_rounds)
            new_ranker.bump()
            ranker = new_ranker
            rec.swap_model(ranker)
            n_retrains += 1
            last_retrain = now
            model_ver_history.append((now, ranker.version))
            train_buffer = []

    consumer.flush_all(test_requests[-1].ts + 1 if test_requests else 0)

    snapshot = pd.concat(snap_frames, ignore_index=True) if snap_frames else pd.DataFrame()

    fb_df = pd.DataFrame(fb_rows)
    if not fb_df.empty:
        by_id = {o.event_id: o for o in consumer.outcomes}
        fb_df["neighbors"] = [
            len(by_id[e].demoted) if e in by_id else 0 for e in fb_df["event_id"]
        ]
        fb_df["control_latency_ms"] = [
            by_id[e].latency_ms if e in by_id else 0.0 for e in fb_df["event_id"]
        ]
        fb_df["neighbor_ids"] = [
            ",".join(n for n, _ in by_id[e].demoted) if e in by_id else "" for e in fb_df["event_id"]
        ]

    dispatch_df = pd.DataFrame(
        [
            {
                "event_id": d.event_id,
                "user_id": d.user_id,
                "item_id": d.item_id,
                "event_time": d.event_time,
                "dispatch_time": d.dispatch_time,
                "trigger": d.trigger,
                "delay_ms": d.delay_ms,
            }
            for d in consumer.dispatched
        ]
    )

    return ReplayOutput(
        exp_id=exp_id,
        requests=pd.DataFrame(req_rows),
        slots=pd.DataFrame(slot_rows, columns=SLOT_COLUMNS),
        feedback=fb_df,
        dispatch=dispatch_df,
        snapshot=snapshot,
        instructions=pd.DataFrame(ins_rows),
        meta={
            "n_requests": len(req_rows),
            "n_retrains": n_retrains,
            "model_versions": model_ver_history,
            "control_p99_ms": control.latency_p99(),
            "dispatch": consumer.delay_stats(),
            "late_dropped": consumer.late_dropped,
            "rank_backend": "lightgbm",
            "diffusion_backend": control.index.backend if control.index else "none",
            "retrain_audit": audit_meta,
        },
    )
