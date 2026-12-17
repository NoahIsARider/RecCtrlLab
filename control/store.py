"""Tiny TTL key-value store with two backends.

Replay drives simulated event-time clocks, so expiry is expressed as an absolute
timestamp in milliseconds rather than a relative TTL. Redis is used when it is
reachable (the `streaming` profile) and the local dict is used otherwise; the
interface is identical so the control plane never branches on backend.
"""

from __future__ import annotations

import json
import math
import os
import threading
from typing import Any, Protocol


class KV(Protocol):
    def set(self, key: str, value: Any, expires_at_ms: float) -> None: ...

    def get(self, key: str, now_ms: float) -> Any | None: ...

    def scan(self, prefix: str, now_ms: float) -> dict[str, Any]: ...

    def delete(self, key: str) -> None: ...


class LocalKV:
    """Process-local store. Single-machine default; no cross-process guarantees."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[Any, float]] = {}
        self._lock = threading.Lock()

    def set(self, key: str, value: Any, expires_at_ms: float) -> None:
        with self._lock:
            self._data[key] = (value, float(expires_at_ms))

    def get(self, key: str, now_ms: float) -> Any | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            value, exp = item
            if exp <= now_ms:
                self._data.pop(key, None)
                return None
            return value

    def scan(self, prefix: str, now_ms: float) -> dict[str, Any]:
        with self._lock:
            out = {}
            dead = []
            for k, (v, exp) in self._data.items():
                if not k.startswith(prefix):
                    continue
                if exp <= now_ms:
                    dead.append(k)
                    continue
                out[k] = v
            for k in dead:
                self._data.pop(k, None)
            return out

    def delete(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)


class RedisKV:
    """Redis backend. TTL is rounded up to the next second (Redis granularity)."""

    def __init__(self, url: str | None = None) -> None:
        import redis  # imported lazily so core profile needs no redis package

        self._r = redis.Redis.from_url(url or os.environ.get("RCL_REDIS_URL", "redis://localhost:6379/0"))

    def set(self, key: str, value: Any, expires_at_ms: float) -> None:
        now = _wall_ms()
        ttl = max(1, int(math.ceil((expires_at_ms - now) / 1000.0)))
        self._r.set(key, json.dumps(value), ex=ttl)

    def get(self, key: str, now_ms: float) -> Any | None:
        raw = self._r.get(key)
        return None if raw is None else json.loads(raw)

    def scan(self, prefix: str, now_ms: float) -> dict[str, Any]:
        out = {}
        for k in self._r.scan_iter(match=f"{prefix}*", count=500):
            raw = self._r.get(k)
            if raw is not None:
                out[k.decode() if isinstance(k, bytes) else k] = json.loads(raw)
        return out

    def delete(self, key: str) -> None:
        self._r.delete(key)


def _wall_ms() -> float:
    import time

    return time.time() * 1000.0


def make_store(kind: str | None = None) -> KV:
    kind = (kind or os.environ.get("RCL_STORE", "local")).lower()
    if kind == "redis":
        try:
            return RedisKV()
        except Exception:
            # degradation matrix: redis missing -> local dict, flagged in run meta
            return LocalKV()
    return LocalKV()
