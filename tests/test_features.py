from __future__ import annotations

import numpy as np
import pandas as pd

from adapters.schema import Dataset, ItemTable
from features.compute import FEATURE_COLUMNS, MODEL_FEATURES, FeatureConfig, FeatureState
from features.pit_join import build_samples


def tiny_dataset(n_items: int = 40, n_users: int = 4, n_requests: int = 30, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_requests):
        rid = f"r{r:04d}"
        for k in range(4):
            rows.append(
                {
                    "request_id": rid,
                    "user_id": f"u{r % n_users}",
                    "item_id": f"i{int(rng.integers(0, n_items)):03d}",
                    "ts": 1_700_000_000_000 + r * 600_000,
                    "is_click": int(rng.random() < 0.35),
                    "is_like": 0,
                    "is_hate": int(rng.random() < 0.08),
                    "long_view": 0,
                    "play_ratio": 0.5,
                    "is_rand": 0,
                    "tab": "rec",
                }
            )
    df = pd.DataFrame(rows).drop_duplicates(["request_id", "item_id"])
    item_ids = [f"i{i:03d}" for i in range(n_items)]
    emb = rng.normal(size=(n_items, 8)).astype(np.float32)
    items = ItemTable(
        item_ids=item_ids,
        categories=np.array(["c0"] * n_items, dtype=object),
        popularity=np.ones(n_items),
        embeddings=emb,
    )
    return Dataset(name="tiny", interactions=df, items=items, seed=seed)


def test_feature_columns_are_stable():
    ds = tiny_dataset()
    st = FeatureState(ds.items, FeatureConfig(300))
    row = st.vector("u0", "i001", 1_700_000_000_000)
    assert set(row) == set(FEATURE_COLUMNS)
    assert set(MODEL_FEATURES) <= set(FEATURE_COLUMNS)
    # control features are logged but never fed to the model
    assert not ({"ctl_blk_hit", "ctl_demote_weight", "ctl_delta_strength"} & set(MODEL_FEATURES))


def test_pit_samples_never_use_future_state():
    ds = tiny_dataset()
    reqs = ds.requests()
    cut = reqs[10].ts
    pit = build_samples(ds.interactions, ds.items, reqs, FeatureConfig(300), realtime=True, mode="pit")
    early = pit[pit["ts"] <= cut]
    # events after the cut must not have moved the counters of earlier rows
    future_clicks = int(ds.interactions[(ds.interactions["ts"] > cut) & (ds.interactions["is_click"] == 1)].shape[0])
    assert future_clicks > 0
    assert early["u_events"].max() <= 12 * 4


def test_latest_join_leaks_and_pit_does_not():
    ds = tiny_dataset()
    reqs = ds.requests()
    pit = build_samples(ds.interactions, ds.items, reqs, FeatureConfig(300), realtime=True, mode="pit")
    latest = build_samples(ds.interactions, ds.items, reqs, FeatureConfig(300), realtime=True, mode="latest")
    assert pit["u_events"].iloc[0] == 0  # first request sees nothing before it
    assert latest["u_events"].iloc[0] > pit["u_events"].iloc[0]


def test_realtime_switch_zeroes_only_realtime_group():
    ds = tiny_dataset()
    reqs = ds.requests()
    # 10-minute gaps in this fixture, so the window has to span them
    cfg = FeatureConfig(3600)
    on = build_samples(ds.interactions, ds.items, reqs, cfg, realtime=True)
    off = build_samples(ds.interactions, ds.items, reqs, cfg, realtime=False)
    assert on["rt_cnt_5m"].sum() > 0
    assert off["rt_cnt_5m"].sum() == 0
    assert (on["u_events"] == off["u_events"]).all()
