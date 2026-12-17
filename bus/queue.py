"""In-process event bus with the same surface as the Redpanda one.

The core profile must not need a broker, but the consumer contract (idempotency,
watermarks, dual-trigger dispatch) is identical in every profile, so latency
numbers stay comparable when the broker is switched on.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from typing import Any, Callable, Iterable

from adapters.schema import Event


class InProcBus:
    kind = "inproc"

    def __init__(self) -> None:
        self._topics: dict[str, deque[Event]] = {}
        self._lock = threading.Lock()

    def publish(self, topic: str, event: Event) -> None:
        with self._lock:
            self._topics.setdefault(topic, deque()).append(event)

    def consume(self, topic: str, max_items: int = 1000) -> list[Event]:
        with self._lock:
            q = self._topics.get(topic)
            if not q:
                return []
            out = [q.popleft() for _ in range(min(max_items, len(q)))]
            return out

    def depth(self, topic: str) -> int:
        return len(self._topics.get(topic, ()))


class RedisStreamsBus:
    kind = "redis_streams"

    def __init__(self, url: str | None = None) -> None:
        import redis

        self._r = redis.Redis.from_url(url or os.environ.get("RCL_REDIS_URL", "redis://localhost:6379/0"))

    def publish(self, topic: str, event: Event) -> None:
        self._r.xadd(topic, event.model_dump())

    def consume(self, topic: str, max_items: int = 1000) -> list[Event]:
        rows = self._r.xread({topic: "0"}, count=max_items, block=10)
        out = []
        for _, entries in rows or []:
            for entry_id, fields in entries:
                payload = {k.decode(): v.decode() for k, v in fields.items()}
                import json

                payload["context"] = json.loads(payload.get("context", "{}"))
                out.append(Event(**{k: v for k, v in payload.items() if k in Event.model_fields}))
                self._r.xdel(topic, entry_id)
        return out

    def depth(self, topic: str) -> int:
        return int(self._r.xlen(topic))


class RedpandaBus:
    kind = "redpanda"

    def __init__(self, brokers: str | None = None) -> None:
        from confluent_kafka import Consumer, Producer

        brokers = brokers or os.environ.get("RCL_BROKER", "localhost:9092")
        self._producer = Producer({"bootstrap.servers": brokers, "linger.ms": 5})
        self._consumer = Consumer(
            {
                "bootstrap.servers": brokers,
                "group.id": "rec-control-lab",
                "auto.offset.reset": "earliest",
                "enable.auto.commit": True,
            }
        )
        self._subscribed: set[str] = set()

    def publish(self, topic: str, event: Event) -> None:
        import json

        self._producer.produce(topic, json.dumps(event.model_dump()))
        self._producer.poll(0)

    def consume(self, topic: str, max_items: int = 1000) -> list[Event]:
        import json

        if topic not in self._subscribed:
            self._consumer.subscribe([topic])
            self._subscribed.add(topic)
        out = []
        for _ in range(max_items):
            msg = self._consumer.poll(0.05)
            if msg is None or msg.error():
                continue
            out.append(Event(**json.loads(msg.value())))
        return out

    def depth(self, topic: str) -> int:
        return -1


def make_bus(kind: str | None = None) -> Any:
    kind = (kind or os.environ.get("RCL_BUS", "inproc")).lower()
    try:
        if kind == "redpanda":
            return RedpandaBus()
        if kind in {"redis", "redis_streams"}:
            return RedisStreamsBus()
    except Exception:
        pass
    return InProcBus()


def drain(bus: Any, topic: str, handler: Callable[[Event], None], max_items: int = 1000) -> int:
    n = 0
    for e in bus.consume(topic, max_items):
        handler(e)
        n += 1
    return n


def replay_events(events: Iterable[Event], bus: Any, topic: str = "events") -> int:
    n = 0
    for e in events:
        bus.publish(topic, e)
        n += 1
    return n
