from __future__ import annotations

from control.params import Mechanisms, Params
from replay.simulator import build_pools, simulate
from tests.test_features import tiny_dataset


def _params(**kw) -> Params:
    base = dict(max_requests=200, train_ratio=0.5, retrain_every_s=86_400, lgb_trees=20)
    base.update(kw)
    return Params.load(overrides=base)


def test_pools_are_deterministic_and_disjoint_from_page():
    ds = tiny_dataset()
    reqs = ds.requests()[:10]
    a = build_pools(ds, reqs, n_distractors=5, seed=42)
    b = build_pools(ds, reqs, n_distractors=5, seed=42)
    assert a == b
    for r in reqs:
        assert set(r.items) <= set(a[r.request_id])
        assert len(a[r.request_id]) == len(set(a[r.request_id]))


def test_control_layer_suppresses_something():
    ds = tiny_dataset()
    p = _params(mechanisms=Mechanisms(rule_block=True, realtime_feat=True, periodic_retrain=False, llm_delta=False))
    out = simulate(ds, p, exp_id="t_on")
    assert len(out.feedback) > 0, "no negative feedback in window; test data is broken"
    assert out.slots["cf_shown"].sum() > 0
    assert (out.slots["shown"] == 1).sum() == out.requests["n_shown"].sum()


def test_control_off_never_suppresses():
    ds = tiny_dataset()
    p = _params(mechanisms=Mechanisms(rule_block=False, realtime_feat=False, periodic_retrain=False, llm_delta=False))
    out = simulate(ds, p, exp_id="t_off")
    suppressed = out.slots[(out.slots["cf_shown"] == 1) & (out.slots["shown"] == 0)]
    assert len(suppressed) == 0


def test_snapshot_keys_are_unique():
    ds = tiny_dataset()
    p = _params()
    out = simulate(ds, p, exp_id="t_snap", collect_snapshot=True)
    assert not out.snapshot.duplicated(["request_id", "item_id"]).any()
    assert out.snapshot["score"].notna().all()
