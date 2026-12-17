"""Dataset cache.

Building the synthetic set and re-deriving request pages costs seconds; replaying
a grid of parameters costs minutes. The cache keeps `make reproduce` honest about
using one dataset across every cell instead of regenerating subtly different data.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from adapters.base import build
from adapters.schema import Dataset

CACHE = Path("data/cache")


def load_dataset(
    adapter: str = "synthetic",
    path: str | Path = "data",
    seed: int = 42,
    max_events: int = 120_000,
    use_cache: bool = True,
    **kwargs,
) -> Dataset:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(
        json.dumps([adapter, str(path), seed, max_events, sorted(kwargs.items())], sort_keys=True).encode()
    ).hexdigest()[:10]
    cache_dir = CACHE / f"{adapter}_{seed}_{key}"
    if use_cache and (cache_dir / "interactions.parquet").exists():
        ds = Dataset.read_parquet(cache_dir, name=adapter)
        ds.seed = seed
        return ds
    ds = build(adapter, path, seed=seed, max_events=max_events, **kwargs)
    ds.write_parquet(cache_dir)
    return ds
