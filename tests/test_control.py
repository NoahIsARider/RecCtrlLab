from __future__ import annotations

from control.delta import DeltaChain, DeltaConflict, DeltaError, DeltaOp, DeltaVersion
from control.diffusion import NeighborIndex
from control.params import Mechanisms, Params
from control.state import ControlState
from control.store import LocalKV
from tests.test_features import tiny_dataset


def _params(**kw) -> Params:
    return Params.load(overrides=kw)


def test_blacklist_expires_at_ttl():
    ds = tiny_dataset()
    p = _params(blk_ttl=60, diff_topk=0)
    cs = ControlState(params=p, store=LocalKV(), index=NeighborIndex(ds.items, prefer_faiss=False))
    cs.apply_feedback("u0", "i001", ts=1_000_000)
    assert cs.blocked("u0", "i001", 1_000_000)
    assert cs.blocked("u0", "i001", 1_059_000)
    assert not cs.blocked("u0", "i001", 1_060_001)


def test_diffusion_respects_theta_and_topk():
    ds = tiny_dataset()
    p = _params(diff_theta=0.0, diff_topk=5)
    cs = ControlState(params=p, store=LocalKV(), index=NeighborIndex(ds.items, prefer_faiss=False))
    out = cs.apply_feedback("u0", "i001", ts=1_000_000)
    assert 0 < len(out.demoted) <= 5

    strict = ControlState(
        params=p.replace(diff_theta=0.999),
        store=LocalKV(),
        index=NeighborIndex(ds.items, prefer_faiss=False),
    )
    assert strict.apply_feedback("u0", "i001", ts=1_000_000).demoted == []


def test_rule_block_switch_off_writes_nothing():
    ds = tiny_dataset()
    p = _params(mechanisms=Mechanisms(rule_block=False))
    cs = ControlState(params=p, store=LocalKV(), index=NeighborIndex(ds.items, prefer_faiss=False))
    cs.apply_feedback("u0", "i001", ts=1_000_000)
    assert not cs.blocked("u0", "i001", 1_000_000)
    assert cs.demote_weight("u0", "i001", 1_000_000) == 0.0


def test_delta_validation_and_conflict():
    p = _params()
    cs = ControlState(params=p, store=LocalKV())
    v1 = DeltaVersion("delta-0001", "u1", [DeltaOp("category", "c01", "down", 0.8)], parsed_at=0)
    cs.apply_delta(v1)
    assert cs.delta_strength("u1", 1000, "c01") < 0

    v2 = DeltaVersion("delta-0002", "u1", [DeltaOp("category", "c01", "up", 0.5)], parsed_at=2000)
    try:
        cs.apply_delta(v2)
    except DeltaConflict:
        pass
    else:
        raise AssertionError("opposite op on the same target must conflict")

    cs.apply_delta(v2, override=True)
    assert cs.delta_strength("u1", 3000, "c01") > 0

    bad = DeltaVersion("delta-0003", "u1", [DeltaOp("category", "c01", "boost", 0.5)], parsed_at=3000)
    try:
        cs.apply_delta(bad)
    except DeltaError:
        pass
    else:
        raise AssertionError("unknown op must be rejected")


def test_delta_expiry_falls_back_to_parent():
    cs = ControlState(params=_params(), store=LocalKV())
    v1 = DeltaVersion("delta-0001", "u1", [DeltaOp("category", "c01", "down", 0.8)], parsed_at=0, ttl_s=10)
    v2 = DeltaVersion("delta-0002", "u1", [DeltaOp("category", "c02", "up", 0.5)], parsed_at=5_000, ttl_s=10)
    cs.apply_delta(v1)
    cs.apply_delta(v2)
    assert cs.delta_strength("u1", 12_000, "c02") > 0
    assert cs.delta_strength("u1", 12_000, "c01") == 0.0


def test_chain_roundtrip(tmp_path):
    chain = DeltaChain()
    chain.add(DeltaVersion("delta-0001", "u1", [DeltaOp("category", "c01", "down", 0.8)], parsed_at=0))
    path = chain.dump(tmp_path / "deltas.jsonl")
    back = DeltaChain.load(path)
    assert len(back) == 1
    assert back.versions[0].ops[0].value == "c01"
