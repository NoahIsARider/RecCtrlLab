"""Strict schema for the instruction -> delta contract (DESIGN.md §5.4).

The model is allowed to emit JSON only. Anything else is a parse failure, and a
parse failure is never repaired silently: it retries once, then falls back,
because a silently mangled delta would be indistinguishable from a wrong one.
"""

from __future__ import annotations

import json
from typing import Any

from control.delta import FIELD_WHITELIST, OP_WHITELIST, DeltaError, DeltaOp, DeltaVersion

DELTA_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["ops"],
    "additionalProperties": False,
    "properties": {
        "ops": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "required": ["field", "value", "op", "strength"],
                "additionalProperties": False,
                "properties": {
                    "field": {"enum": sorted(FIELD_WHITELIST)},
                    "value": {"type": "string", "minLength": 1},
                    "op": {"enum": sorted(OP_WHITELIST)},
                    "strength": {"type": "number", "minimum": 0, "maximum": 1},
                },
            },
        },
        "ttl": {"type": "string", "pattern": r"^[0-9]+[smhd]$"},
    },
}

TTL_UNITS = {"s": 1, "m": 60, "h": 3_600, "d": 86_400}


def parse_ttl(text: str | None, default_s: float = 604_800.0) -> float:
    if not text:
        return default_s
    text = text.strip()
    if not text:
        return default_s
    unit = text[-1]
    if unit not in TTL_UNITS:
        raise DeltaError(f"unparseable ttl {text!r}")
    try:
        value = float(text[:-1])
    except ValueError as exc:
        raise DeltaError(f"unparseable ttl {text!r}") from exc
    if value <= 0:
        raise DeltaError("ttl must be positive")
    return value * TTL_UNITS[unit]


def delta_from_payload(
    payload: dict[str, Any],
    *,
    user_id: str,
    version: str,
    source_text: str = "",
    parsed_at: int = 0,
    parser: str = "rule",
    default_ttl_s: float = 604_800.0,
) -> DeltaVersion:
    if not isinstance(payload, dict):
        raise DeltaError("payload must be a JSON object")
    raw_ops = payload.get("ops")
    if not isinstance(raw_ops, list):
        raise DeltaError("payload must contain an `ops` array")
    ops = []
    for raw in raw_ops:
        if not isinstance(raw, dict):
            raise DeltaError("each op must be an object")
        ops.append(
            DeltaOp(
                field=str(raw.get("field", "")),
                value=str(raw.get("value", "")),
                op=str(raw.get("op", "")),
                strength=float(raw.get("strength", 0.0)),
            )
        )
    delta = DeltaVersion(
        version=version,
        user_id=user_id,
        ops=ops,
        source_text=source_text,
        parsed_at=parsed_at,
        ttl_s=parse_ttl(payload.get("ttl"), default_ttl_s),
        parser=parser,
    )
    delta.validate()
    return delta


def dumps(delta: DeltaVersion) -> str:
    return json.dumps(delta.as_dict(), ensure_ascii=False)
