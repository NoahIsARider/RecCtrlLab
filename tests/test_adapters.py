"""Schema-level checks for real adapters (no dataset download required)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adapters.kuairand_1k import make_kuairand


def _write_kuairand(tmp_path, *, hate_col: str | None = "is_hate") -> None:
    log = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2"],
            "video_id": ["v1", "v2", "v1", "v2"],
            "timestamp": [1_700_000_000, 1_700_000_000, 1_700_003_600, 1_700_003_600],
            "is_click": [1, 0, 1, 0],
            "is_like": [0, 0, 1, 0],
            "is_random": [0, 1, 0, 1],
            "play_time_ms": [120, 40, 900, 60],
            "duration_ms": [1_000, 1_000, 1_000, 1_000],
            "tab": ["rec", "rec", "hot", "hot"],
        }
    )
    if hate_col:
        log[hate_col] = [1, 0, 0, 0]
    log.to_csv(tmp_path / "log_standard_1k.csv", index=False)
    pd.DataFrame(
        {"video_id": ["v1", "v2"], "tag": ["food,travel", "game news"]}
    ).to_csv(tmp_path / "video_features_basic_1k.csv", index=False)


def test_kuairand_adapter_reads_hate_tags_and_random_exposure(tmp_path) -> None:
    _write_kuairand(tmp_path)
    ds = make_kuairand(tmp_path, seed=7)
    df = ds.interactions
    assert ds.name == "kuairand_1k"
    assert int(df["is_hate"].sum()) == 1
    assert int(df["is_rand"].sum()) == 2
    assert set(df["request_id"].astype(str).str.startswith("u")) == {True}
    assert (df["ts"] >= 1_700_000_000_000).all()  # seconds converted to ms
    assert df["ts"].max() - df["ts"].min() == 3_600_000
    assert set(ds.items.categories.tolist()) == {"food", "game"}
    assert ds.items.embeddings.shape == (2, 32)
    assert ds.meta["released_random_exposure"] is True
    assert not df.duplicated(["request_id", "item_id"]).any()


def test_kuairand_adapter_accepts_is_dislike_alias(tmp_path) -> None:
    _write_kuairand(tmp_path, hate_col="is_dislike")
    ds = make_kuairand(tmp_path)
    assert int(ds.interactions["is_hate"].sum()) == 1


def test_kuairand_adapter_fails_loudly_without_hate_signal(tmp_path) -> None:
    _write_kuairand(tmp_path, hate_col=None)
    with pytest.raises(ValueError, match="is_hate"):
        make_kuairand(tmp_path)


def test_synthetic_hard_embeddings_bind_theta() -> None:
    from adapters.base import build

    ds = build("synthetic_hard", "data", seed=42)
    emb = ds.items.embeddings
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = emb @ emb.T
    cats = ds.items.categories
    same = np.array([cats[i] == cats[j] for i in range(len(cats)) for j in range(len(cats)) if i < j])
    vals = np.array([sim[i, j] for i in range(len(cats)) for j in range(len(cats)) if i < j])
    assert vals[same].mean() > 0.85
    assert vals[~same].mean() < 0.70
    assert ((vals > 0.70) & (vals < 0.95)).any()  # the sweep can change the diffusion set
