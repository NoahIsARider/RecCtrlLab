from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adapters.schema import Event, time_split, validate_interactions


def test_event_rejects_negative_time():
    with pytest.raises(ValueError):
        Event(event_time=-1, ingest_time=0, user_id="u", type="click")


def test_event_rejects_ingest_before_event():
    with pytest.raises(ValueError):
        Event(event_time=1000, ingest_time=999, user_id="u", type="click")


def test_validate_requires_columns():
    df = pd.DataFrame({"user_id": ["u"]})
    with pytest.raises(ValueError, match="missing columns"):
        validate_interactions(df)


def test_validate_rejects_duplicate_slot(mini_frame):
    dup = pd.concat([mini_frame, mini_frame.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        validate_interactions(dup)


def test_time_split_is_ordered(mini_frame):
    train, test = time_split(mini_frame, 0.5)
    assert train["ts"].max() <= test["ts"].min()
    assert len(train) + len(test) == len(mini_frame)


def test_validate_clips_play_ratio(mini_frame):
    df = mini_frame.copy()
    df.loc[0, "play_ratio"] = 4.0
    out = validate_interactions(df)
    assert out["play_ratio"].max() <= 1.0


@pytest.fixture(scope="session")
def mini_frame():
    rng = np.random.default_rng(0)
    rows = []
    for r in range(60):
        rid = f"r{r:03d}"
        for k in range(4):
            rows.append(
                {
                    "request_id": rid,
                    "user_id": f"u{r % 6}",
                    "item_id": f"i{int(rng.integers(0, 30)):03d}",
                    "ts": 1_700_000_000_000 + r * 60_000,
                    "is_click": int(rng.random() < 0.4),
                    "is_like": 0,
                    "is_hate": int(rng.random() < 0.05),
                    "long_view": 0,
                    "play_ratio": float(rng.random()),
                    "is_rand": int(rng.random() < 0.2),
                    "tab": "rec",
                }
            )
    df = pd.DataFrame(rows).drop_duplicates(["request_id", "item_id"])
    return df
