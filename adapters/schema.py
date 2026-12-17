"""Unified event and dataset contract.

Every adapter must produce a `Dataset` whose interaction table passes
`validate_interactions`, and an `ItemTable` with L2-normalised embeddings.
Nothing downstream is allowed to know which dataset it came from.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

EventType = Literal["exposure", "click", "dislike", "hate", "skip", "play", "instruction"]

INTERACTION_COLUMNS = [
    "request_id",
    "user_id",
    "item_id",
    "ts",
    "is_click",
    "is_like",
    "is_hate",
    "long_view",
    "play_ratio",
    "is_rand",
    "tab",
]


class Event(BaseModel):
    """The only event shape that crosses module boundaries (DESIGN.md §5.1)."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    event_time: int
    ingest_time: int
    user_id: str
    item_id: str = ""
    request_id: str = ""
    type: EventType
    value: float | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    model_ver: str = ""
    feat_ver: str = ""
    delta_ver: str = ""
    exp_id: str = ""

    @field_validator("event_time")
    @classmethod
    def _non_negative_time(cls, v: int) -> int:
        if v < 0:
            raise ValueError("event_time must be a non-negative epoch in milliseconds")
        return v

    @field_validator("ingest_time")
    @classmethod
    def _ingest_not_before_event(cls, v: int, info) -> int:
        et = info.data.get("event_time")
        if et is not None and v < et:
            raise ValueError("ingest_time must not precede event_time")
        return v


EVENT_COLUMNS = list(Event.model_fields.keys())


def event_frame(events: Iterable[Event]) -> pd.DataFrame:
    rows = [e.model_dump() for e in events]
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    if len(df):
        df["context"] = df["context"].apply(lambda c: c or {})
    return df


@dataclass
class ItemTable:
    item_ids: list[str]
    categories: np.ndarray  # (n_items,) str
    popularity: np.ndarray  # (n_items,) float, exp-count
    embeddings: np.ndarray  # (n_items, dim) float32, L2-normalised

    def __post_init__(self) -> None:
        self._index = {iid: i for i, iid in enumerate(self.item_ids)}
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings = (self.embeddings / np.clip(norms, 1e-9, None)).astype(np.float32)

    def __len__(self) -> int:
        return len(self.item_ids)

    def index_of(self, item_id: str) -> int | None:
        return self._index.get(item_id)

    def category_of(self, item_id: str) -> str:
        i = self._index.get(item_id)
        return "unknown" if i is None else str(self.categories[i])

    def embedding(self, item_id: str) -> np.ndarray | None:
        i = self._index.get(item_id)
        return None if i is None else self.embeddings[i]


@dataclass(frozen=True)
class Request:
    """One page of recommendations as it appeared in the log."""

    request_id: str
    user_id: str
    ts: int
    items: tuple[str, ...]
    clicks: tuple[int, ...]
    feedback: tuple[int, ...]  # 1 where the user gave explicit negative feedback
    is_rand: bool


@dataclass
class Dataset:
    name: str
    interactions: pd.DataFrame
    items: ItemTable
    seed: int = 42
    meta: dict[str, Any] = field(default_factory=dict)
    _requests: list["Request"] | None = field(default=None, repr=False)

    @property
    def users(self) -> list[str]:
        return sorted(self.interactions["user_id"].unique().tolist())

    def requests(self) -> list["Request"]:
        if self._requests is not None:
            return self._requests
        df = self.interactions
        codes, uniques = pd.factorize(df["request_id"].to_numpy())
        order = np.argsort(codes, kind="stable")
        sorted_codes = codes[order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1]
        ends = np.r_[starts[1:], len(order)]
        user_np = df["user_id"].to_numpy()[order]
        ts_np = df["ts"].to_numpy()[order]
        item_np = df["item_id"].to_numpy()[order]
        click_np = df["is_click"].to_numpy()[order]
        hate_np = df["is_hate"].to_numpy()[order]
        rand_np = df["is_rand"].to_numpy()[order]
        out: list[Request] = []
        for c, s, e in zip(sorted_codes[starts], starts, ends):
            s, e = int(s), int(e)
            out.append(
                Request(
                    request_id=str(uniques[c]),
                    user_id=str(user_np[s]),
                    ts=int(ts_np[s]),
                    items=tuple(item_np[s:e]),
                    clicks=tuple(int(v) for v in click_np[s:e]),
                    feedback=tuple(int(v) for v in hate_np[s:e]),
                    is_rand=bool(rand_np[s]),
                )
            )
        out.sort(key=lambda r: r.ts)
        self._requests = out
        return out

    def events(self) -> Iterator[Event]:
        """Exposure + feedback events in time order, for the bus and for replay."""
        df = self.interactions.sort_values("ts", kind="mergesort")
        now_ms = int(time.time() * 1000)
        for row in df.itertuples(index=False):
            ctx = {
                "category": self.items.category_of(row.item_id),
                "tab": str(row.tab),
                "is_random_exposure": bool(row.is_rand),
            }
            yield Event(
                event_id=f"{row.request_id}:{row.item_id}:exp",
                event_time=int(row.ts),
                ingest_time=now_ms,
                user_id=str(row.user_id),
                item_id=str(row.item_id),
                request_id=str(row.request_id),
                type="exposure",
                context=ctx,
            )
            if int(row.is_click):
                yield Event(
                    event_id=f"{row.request_id}:{row.item_id}:click",
                    event_time=int(row.ts) + 1,
                    ingest_time=now_ms,
                    user_id=str(row.user_id),
                    item_id=str(row.item_id),
                    request_id=str(row.request_id),
                    type="click",
                    value=float(row.play_ratio),
                    context=ctx,
                )
            if int(row.is_hate):
                yield Event(
                    event_id=f"{row.request_id}:{row.item_id}:hate",
                    event_time=int(row.ts) + 2,
                    ingest_time=now_ms,
                    user_id=str(row.user_id),
                    item_id=str(row.item_id),
                    request_id=str(row.request_id),
                    type="dislike",
                    value=1.0,
                    context=ctx,
                )

    def write_parquet(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.interactions.to_parquet(directory / "interactions.parquet", index=False)
        pd.DataFrame(
            {
                "item_id": self.items.item_ids,
                "category": self.items.categories,
                "popularity": self.items.popularity,
            }
        ).to_parquet(directory / "items.parquet", index=False)
        np.save(directory / "embeddings.npy", self.items.embeddings)

    @classmethod
    def read_parquet(cls, directory: Path, name: str = "dataset") -> "Dataset":
        inter = pd.read_parquet(directory / "interactions.parquet")
        items_df = pd.read_parquet(directory / "items.parquet")
        emb = np.load(directory / "embeddings.npy")
        items = ItemTable(
            item_ids=items_df["item_id"].astype(str).tolist(),
            categories=items_df["category"].astype(str).to_numpy(),
            popularity=items_df["popularity"].astype(float).to_numpy(),
            embeddings=emb.astype(np.float32),
        )
        return cls(name=name, interactions=inter, items=items)


def validate_interactions(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in INTERACTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"interaction table is missing columns: {missing}")
    out = df[INTERACTION_COLUMNS].copy()
    out["ts"] = out["ts"].astype("int64")
    for c in ("is_click", "is_like", "is_hate", "long_view", "is_rand"):
        out[c] = out[c].fillna(0).astype("int8")
    out["play_ratio"] = out["play_ratio"].fillna(0.0).astype("float32").clip(0.0, 1.0)
    out["user_id"] = out["user_id"].astype(str)
    out["item_id"] = out["item_id"].astype(str)
    out["request_id"] = out["request_id"].astype(str)
    out["tab"] = out["tab"].astype(str)
    if out.duplicated(["request_id", "item_id"]).any():
        raise ValueError("(request_id, item_id) must be unique; dedupe before validating")
    return out.reset_index(drop=True)


def time_split(df: pd.DataFrame, train_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-ordered split. Random splits inflate every metric and are not allowed."""
    ordered = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    cut = int(len(ordered) * train_ratio)
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()
