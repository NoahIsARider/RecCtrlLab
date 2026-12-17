"""Snapshot dump / replay (DESIGN.md §5.3).

Snapshots are the training source of truth: samples are derived from what the
ranker actually saw, not recomputed later from raw KV state. Fields are trimmed
to the model's need plus the version quadruple, which keeps the parquet small
enough that async writes never touch the request latency budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from features.compute import FEATURE_COLUMNS, MODEL_FEATURES


@dataclass
class SnapshotWriter:
    path: Path
    rows: list[dict[str, Any]] = field(default_factory=list)
    flushed: int = 0

    def add_many(
        self,
        *,
        request_id: str,
        user_id: str,
        ts: int,
        item_ids: list[str],
        frame: pd.DataFrame,
        scores: list[float],
        shown: list[int],
        labels: dict[str, int] | None = None,
        versions: dict[str, str] | None = None,
        arm: dict[str, int] | None = None,
    ) -> None:
        versions = versions or {}
        arm = arm or {}
        labels = labels or {}
        for k, item_id in enumerate(item_ids):
            row = {
                "request_id": request_id,
                "user_id": user_id,
                "item_id": item_id,
                "ts": int(ts),
                "created_timestamp": int(ts),
                "score": float(scores[k]),
                "rank": k,
                "shown": int(shown[k]),
                "label_click": int(labels.get(item_id, 0)),
                "model_ver": versions.get("model_ver", ""),
                "feat_ver": versions.get("feat_ver", ""),
                "delta_ver": versions.get("delta_ver", ""),
                "exp_id": versions.get("exp_id", ""),
            }
            row.update({f"arm_{k2}": int(v) for k2, v in arm.items()})
            for col in FEATURE_COLUMNS:
                row[col] = float(frame.iloc[k][col])
            self.rows.append(row)

    def extend_from_frame(self, df: pd.DataFrame) -> None:
        self.rows.extend(df.to_dict("records"))

    def flush(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(self.rows)
        if self.path.exists():
            old = pd.read_parquet(self.path)
            df = pd.concat([old, df], ignore_index=True)
        df.to_parquet(self.path, index=False)
        self.flushed += len(self.rows)
        self.rows = []
        return self.path


def to_training_frame(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Snapshot -> training samples. Label comes from the log, features from serving."""
    need = ["request_id", "user_id", "item_id", "ts", "label_click"] + MODEL_FEATURES
    missing = [c for c in need if c not in snapshot.columns]
    if missing:
        raise ValueError(f"snapshot is missing {missing}")
    return snapshot[need].rename(columns={"label_click": "label"}).copy()


def read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
