from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from metrics import control as ctl
from metrics.offline import auc, ece, gauc, logloss, ndcg_at_k, wilson_interval


def test_auc_known_values():
    y = np.array([0, 1])
    assert auc(y, np.array([0.1, 0.9])) == 1.0
    assert auc(y, np.array([0.9, 0.1])) == 0.0
    assert auc(y, np.array([0.5, 0.5])) == 0.5  # ties average out
    assert math.isnan(auc(np.array([1, 1]), np.array([0.2, 0.3])))


def test_gauc_skips_single_class_users():
    df = pd.DataFrame(
        {
            "user_id": ["a", "a", "b", "b"],
            "label": [1, 0, 1, 1],
            "score": [0.9, 0.1, 0.4, 0.6],
        }
    )
    assert gauc(df) == 1.0  # user b is dropped, not counted as 0.5


def test_ndcg_perfect_ranking():
    labels = np.array([1, 0, 0])
    assert ndcg_at_k(labels, np.array([0.9, 0.5, 0.1]), 3) == 1.0
    # with one positive and k=3 the worst ordering still earns 1/log2(4)=0.5 of IDCG
    assert ndcg_at_k(labels, np.array([0.1, 0.5, 0.9]), 3) == 0.5


def test_ece_and_logloss():
    probs = np.array([0.0, 1.0])
    labels = np.array([0.0, 1.0])
    assert ece(probs, labels) < 0.02
    assert logloss(probs, labels) < 0.02


def test_wilson_interval_contains_point():
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi


def _slots():
    rows = [
        # request 1: seed item suppressed by blacklist
        dict(request_id="r1", user_id="u", ts=100, item_id="seed", cf_shown=1, shown=0, reason="blacklist",
             demote_w=0.0, label_click=0, label_hate=1, logged=1, is_rand=0),
        dict(request_id="r1", user_id="u", ts=100, item_id="other", cf_shown=1, shown=1, reason="",
             demote_w=0.0, label_click=1, label_hate=0, logged=1, is_rand=0),
        # request 2: diffused neighbour suppressed
        dict(request_id="r2", user_id="u", ts=200, item_id="nb", cf_shown=1, shown=0, reason="demote",
             demote_w=0.9, label_click=0, label_hate=0, logged=1, is_rand=1),
        dict(request_id="r2", user_id="u", ts=200, item_id="x", cf_shown=1, shown=1, reason="",
             demote_w=0.0, label_click=0, label_hate=0, logged=1, is_rand=0),
    ]
    return pd.DataFrame(rows)


def _requests():
    return pd.DataFrame(
        {"request_id": ["r1", "r2"], "user_id": ["u", "u"], "ts": [100, 200], "n_pool": [2, 2], "n_logged": [2, 2]}
    )


def test_sweep_counts_direct_and_diffuse():
    fb = pd.DataFrame(
        [{"user_id": "u", "item_id": "seed", "t0": 50, "neighbor_ids": "nb", "event_id": "e1"}]
    )
    out = ctl.sweep(_slots(), fb, _requests(), T=5)
    assert out["direct"] == 1
    assert out["diffuse"] == 1
    assert out["total"] == 2


def test_cdr_flags_innocent_suppression():
    fb = pd.DataFrame([{"user_id": "u", "item_id": "seed", "t0": 50, "neighbor_ids": "nb", "event_id": "e1"}])
    out = ctl.cdr(_slots(), fb, theta=0.85)
    assert out["n_suppressed"] == 2
    assert out["content_n"] == 1  # "nb" was never disliked by the user
    assert 0.0 <= out["content"] <= 1.0


def test_l_effect_requires_attributable_suppression():
    fb = pd.DataFrame([{"user_id": "u", "item_id": "seed", "t0": 50, "neighbor_ids": "", "event_id": "e1"}])
    slots = _slots()
    res = ctl.l_effect(slots, _requests(), fb, W=1, delta=0.5, T_max=5, baseline_window=5)
    # no prior exposure of the target -> baseline is zero -> censored, not a fake 0
    assert res["median_lag"] is None
    assert res["censored"] == 1


def test_report_numbers_survive_json_roundtrip():
    payload = {"p": 0.5, "n": 3, "s": "x"}
    assert json.loads(json.dumps(payload)) == payload
