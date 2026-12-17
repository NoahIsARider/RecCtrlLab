"""Adapter protocol and registry (DESIGN.md §5.6)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator, Literal, Protocol, runtime_checkable

import numpy as np

from adapters.schema import Dataset, Event


@runtime_checkable
class Adapter(Protocol):
    name: str

    def load(self, path: Path) -> Iterator[Event]: ...

    def dataset(self, path: Path, **kwargs) -> Dataset: ...

    def item_embeddings(self) -> np.ndarray: ...

    def ground_truth_positive(self, e: Event) -> bool: ...

    def split(self, by: Literal["time"]) -> tuple[list, list]: ...


_REGISTRY: dict[str, Callable[..., Dataset]] = {}


def register(name: str) -> Callable[[Callable[..., Dataset]], Callable[..., Dataset]]:
    def deco(fn: Callable[..., Dataset]) -> Callable[..., Dataset]:
        _REGISTRY[name] = fn
        return fn

    return deco


def build(name: str, path: Path | str = "data", **kwargs) -> Dataset:
    """Resolve an adapter by name. Import side effects populate the registry."""
    import adapters  # noqa: F401  (registers every adapter)

    if name not in _REGISTRY:
        raise ValueError(f"unknown adapter {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](Path(path), **kwargs)


def available() -> list[str]:
    import adapters  # noqa: F401

    return sorted(_REGISTRY)
