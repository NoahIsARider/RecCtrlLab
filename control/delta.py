"""Preference deltas: structured, diffable, replayable.

A delta is a list of ops over readable profile variables, never free text and
never a recommendation message. The chain keeps parent links so any historical
ranking can be replayed with the exact delta version that produced it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

OP_WHITELIST = {"up", "down", "mute"}
FIELD_WHITELIST = {"category", "tag", "author", "item"}


class DeltaError(ValueError):
    pass


class DeltaConflict(DeltaError):
    pass


@dataclass(frozen=True)
class DeltaOp:
    field: str
    value: str
    op: str
    strength: float

    def validate(self) -> None:
        if self.field not in FIELD_WHITELIST:
            raise DeltaError(f"field {self.field!r} not in {sorted(FIELD_WHITELIST)}")
        if self.op not in OP_WHITELIST:
            raise DeltaError(f"op {self.op!r} not in {sorted(OP_WHITELIST)}")
        if not (0.0 <= float(self.strength) <= 1.0):
            raise DeltaError("strength must be within [0, 1]")
        if not str(self.value).strip():
            raise DeltaError("value must be non-empty")


@dataclass
class DeltaVersion:
    version: str
    user_id: str
    ops: list[DeltaOp]
    source_text: str = ""
    parsed_at: int = 0
    ttl_s: float = 604_800.0
    scope: str = "homefeed"
    parent_version: str | None = None
    parser: str = "rule"

    def validate(self) -> None:
        if not self.version.startswith("delta-"):
            raise DeltaError("version must look like delta-0007")
        for op in self.ops:
            op.validate()
        duplicates = {(o.field, o.value, o.op) for o in self.ops}
        if len(duplicates) != len(self.ops):
            raise DeltaError("duplicate ops in one delta")
        if self.ttl_s <= 0:
            raise DeltaError("ttl must be positive")

    def expires_at(self) -> float:
        return float(self.parsed_at) + float(self.ttl_s) * 1000.0

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ops"] = [asdict(o) for o in self.ops]
        d["ttl"] = f"{int(self.ttl_s)}s"
        return d


@dataclass
class DeltaChain:
    versions: list[DeltaVersion] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.versions)

    def next_version(self) -> str:
        return f"delta-{len(self.versions) + 1:04d}"

    def add(self, delta: DeltaVersion, override: bool = False) -> DeltaVersion:
        delta.validate()
        parent = self.current(delta.user_id, delta.parsed_at)
        if parent is not None:
            delta.parent_version = delta.parent_version or parent.version
            conflicts = self.conflicts(parent, delta)
            if conflicts and not override:
                raise DeltaConflict(
                    "delta conflicts with parent "
                    + parent.version
                    + ": "
                    + json.dumps(conflicts, ensure_ascii=False)
                )
        self.versions.append(delta)
        return delta

    @staticmethod
    def conflicts(parent: DeltaVersion, incoming: DeltaVersion) -> list[dict[str, Any]]:
        """Same field+value with the opposite op is a conflict unless explicitly overridden."""
        out = []
        for a in parent.ops:
            for b in incoming.ops:
                if (a.field, a.value) != (b.field, b.value):
                    continue
                opposite = {a.op, b.op} == {"up", "down"} or (a.op == "mute" and b.op != "mute")
                if opposite:
                    out.append({"field": a.field, "value": a.value, "parent": a.op, "incoming": b.op})
        return out

    def current(self, user_id: str, now_ms: float) -> DeltaVersion | None:
        live = [v for v in self.versions if v.user_id == user_id and v.expires_at() > now_ms]
        return live[-1] if live else None

    def at(self, user_id: str, version: str) -> DeltaVersion | None:
        for v in self.versions:
            if v.user_id == user_id and v.version == version:
                return v
        return None

    def signed_strength(self, user_id: str, now_ms: float, category: str, tags: Iterable[str] = ()) -> float:
        """>0 boost, <0 suppress, bounded to [-1, 1]."""
        cur = self.current(user_id, now_ms)
        if cur is None:
            return 0.0
        tags = set(tags or ())
        total = 0.0
        for op in cur.ops:
            hit = (op.field == "category" and op.value == category) or (
                op.field == "tag" and op.value in tags
            )
            if not hit:
                continue
            mag = op.strength * (1.0 if op.op == "mute" else 1.0)
            total += -mag if op.op in {"down", "mute"} else mag
        return float(max(-1.0, min(1.0, total)))

    def dump(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for v in self.versions:
                fh.write(json.dumps(v.as_dict(), ensure_ascii=False) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> "DeltaChain":
        chain = cls()
        if not path.exists():
            return chain
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            ops = [DeltaOp(**o) for o in d["ops"]]
            chain.versions.append(
                DeltaVersion(
                    version=d["version"],
                    user_id=d["user_id"],
                    ops=ops,
                    source_text=d.get("source_text", ""),
                    parsed_at=int(d.get("parsed_at", 0)),
                    ttl_s=float(d.get("ttl_s", 604_800)),
                    scope=d.get("scope", "homefeed"),
                    parent_version=d.get("parent_version"),
                    parser=d.get("parser", "rule"),
                )
            )
        return chain
