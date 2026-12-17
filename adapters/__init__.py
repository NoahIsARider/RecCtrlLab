"""Dataset adapters. Importing this package registers every adapter."""

from adapters import kuairand_1k, mind_small, movielens, qilin, synthetic  # noqa: F401
from adapters.base import Adapter, available, build, register
from adapters.schema import (
    Dataset,
    Event,
    ItemTable,
    Request,
    event_frame,
    time_split,
    validate_interactions,
)

__all__ = [
    "Adapter",
    "Dataset",
    "Event",
    "ItemTable",
    "Request",
    "available",
    "build",
    "event_frame",
    "register",
    "time_split",
    "validate_interactions",
]
