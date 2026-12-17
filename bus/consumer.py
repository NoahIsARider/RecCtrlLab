"""Feedback consumer with dual-trigger dispatch.

Two dispatch paths are implemented because the design claims they matter:
  * timeout    -- a buffered event is flushed after `dispatch_timeout` seconds;
  * session end -- everything for a user flushes when the session gap is exceeded.

The dispatch delay of each path is recorded, not assumed. That distribution is
the honest answer to "how fast does feedback take effect", before any modelling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from adapters.schema import Event
from control.params import Params
from control.state import ControlState, FeedbackOutcome


@dataclass
class DispatchRecord:
    event_id: str
    user_id: str
    item_id: str
    event_time: int
    dispatch_time: int
    trigger: str
    delay_ms: float


@dataclass
class FeedbackConsumer:
    control: ControlState
    params: Params
    seen: set[str] = field(default_factory=set)
    buffer: dict[str, list[Event]] = field(default_factory=dict)
    last_event_ts: dict[str, int] = field(default_factory=dict)
    dispatched: list[DispatchRecord] = field(default_factory=list)
    outcomes: list[FeedbackOutcome] = field(default_factory=list)
    late_dropped: int = 0

    def enqueue(self, event: Event, now_ms: int | None = None) -> bool:
        if event.event_id in self.seen:
            return False
        now_ms = int(now_ms if now_ms is not None else event.event_time)
        if event.event_time < now_ms - self.params.late_tolerance * 1000.0:
            self.late_dropped += 1
            self.seen.add(event.event_id)
            return False
        self.seen.add(event.event_id)
        self.buffer.setdefault(event.user_id, []).append(event)
        self.last_event_ts[event.user_id] = max(self.last_event_ts.get(event.user_id, 0), event.event_time)
        return True

    def deliver_now(self, event: Event, now_ms: int | None = None) -> FeedbackOutcome | None:
        """Event-driven path: apply as soon as the event arrives."""
        if event.event_id in self.seen:
            return None
        now_ms = int(now_ms if now_ms is not None else event.event_time)
        self.seen.add(event.event_id)
        if event.event_time < now_ms - self.params.late_tolerance * 1000.0:
            self.late_dropped += 1
            return None
        outcome = self.control.apply_feedback(
            event.user_id, event.item_id, event.event_time, event.type, event_id=event.event_id
        )
        self.outcomes.append(outcome)
        self.dispatched.append(
            DispatchRecord(
                event_id=event.event_id,
                user_id=event.user_id,
                item_id=event.item_id,
                event_time=event.event_time,
                dispatch_time=now_ms,
                trigger="event",
                delay_ms=float(now_ms - event.event_time),
            )
        )
        return outcome

    def tick(self, now_ms: int) -> list[FeedbackOutcome]:
        """Flush expired buffers. Called before every recommendation request."""
        out: list[FeedbackOutcome] = []
        for user_id in list(self.buffer):
            events = self.buffer[user_id]
            if not events:
                self.buffer.pop(user_id, None)
                continue
            idle = now_ms - self.last_event_ts.get(user_id, 0)
            trigger = None
            if idle >= self.params.session_gap * 1000.0:
                trigger = "session_end"
            elif now_ms - min(e.event_time for e in events) >= self.params.dispatch_timeout * 1000.0:
                trigger = "timeout"
            if trigger is None:
                continue
            for e in events:
                outcome = self.control.apply_feedback(e.user_id, e.item_id, e.event_time, e.type, event_id=e.event_id)
                self.outcomes.append(outcome)
                self.dispatched.append(
                    DispatchRecord(
                        event_id=e.event_id,
                        user_id=e.user_id,
                        item_id=e.item_id,
                        event_time=e.event_time,
                        dispatch_time=int(now_ms),
                        trigger=trigger,
                        delay_ms=float(now_ms - e.event_time),
                    )
                )
                out.append(outcome)
            self.buffer.pop(user_id, None)
        return out

    def flush_all(self, now_ms: int) -> list[FeedbackOutcome]:
        out: list[FeedbackOutcome] = []
        for user_id, events in list(self.buffer.items()):
            for e in events:
                outcome = self.control.apply_feedback(e.user_id, e.item_id, e.event_time, e.type, event_id=e.event_id)
                self.outcomes.append(outcome)
                self.dispatched.append(
                    DispatchRecord(
                        event_id=e.event_id,
                        user_id=e.user_id,
                        item_id=e.item_id,
                        event_time=e.event_time,
                        dispatch_time=int(now_ms),
                        trigger="drain",
                        delay_ms=float(now_ms - e.event_time),
                    )
                )
                out.append(outcome)
            self.buffer.pop(user_id, None)
        return out

    def delay_stats(self) -> dict[str, float]:
        if not self.dispatched:
            return {"count": 0, "p50_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
        delays = sorted(d.delay_ms for d in self.dispatched)
        return {
            "count": len(delays),
            "p50_ms": delays[len(delays) // 2],
            "p99_ms": delays[min(len(delays) - 1, int(round(0.99 * (len(delays) - 1))))],
            "max_ms": delays[-1],
        }
