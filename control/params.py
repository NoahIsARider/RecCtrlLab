"""Parameter registry (DESIGN.md §5.5).

One object is threaded through every module. Every run serialises it verbatim
into runs/<exp_id>/params.json, and figures take their title from it, so a curve
can never be orphaned from the parameters that produced it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@dataclass(frozen=True)
class Mechanisms:
    rule_block: bool = True
    realtime_feat: bool = True
    periodic_retrain: bool = True
    llm_delta: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "Mechanisms":
        d = d or {}
        return cls(**{f.name: bool(d.get(f.name, f.default)) for f in fields(cls)})

    def as_dict(self) -> dict[str, bool]:
        return asdict(self)

    def replace(self, **kw: bool) -> "Mechanisms":
        return replace(self, **kw)

    @property
    def label(self) -> str:
        on = [k for k, v in self.as_dict().items() if v]
        return "base" if not on else "+" + "+".join(on)


@dataclass(frozen=True)
class Params:
    # data
    adapter: str = "synthetic"
    path: str = "data"
    max_events: int = 120_000
    train_ratio: float = 0.6
    max_requests: int = 6_000
    seed: int = 42
    # control plane
    blk_ttl: float = 604_800
    demote_ttl: float = 259_200
    diff_topk: int = 50
    diff_theta: float = 0.85
    penalty_lambda: float = 0.1
    delta_ttl: float = 604_800
    context_window: float = 300
    session_gap: float = 1_800
    dispatch_timeout: float = 2.0
    late_tolerance: float = 30.0
    dispatch_mode: str = "event"  # "event" = flush on arrival, "buffered" = timeout/session-end
    # measurement
    W: int = 3
    delta: float = 0.5
    T: int = 20
    T_max: int = 60
    baseline_window: int = 50
    # ranking
    n_candidates: int = 200
    n_output: int = 20
    lgb_trees: int = 120
    lgb_leaves: int = 31
    lgb_lr: float = 0.05
    retrain_every_s: int = 3_600
    retrain_max_samples: int = 40_000
    # Audit-only knobs. Defaults keep the production replay unchanged:
    # real labels, no train/holdout boundary. E5 sets them explicitly.
    retrain_label_mode: str = "real"  # "real" | "shuffled"
    retrain_holdout_fraction: float = 1.0  # share of replay requests used for retraining
    mechanisms: Mechanisms = field(default_factory=Mechanisms)

    # ---- construction ----------------------------------------------------
    @classmethod
    def load(
        cls,
        path: Path | str | None = None,
        overrides: dict[str, Any] | None = None,
        mechanisms: dict[str, bool] | None = None,
    ) -> "Params":
        path = Path(path) if path else CONFIG_DIR / "params.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        flat: dict[str, Any] = {}
        for section in ("data", "control", "measure", "rank"):
            flat.update(raw.get(section, {}) or {})
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in flat.items() if k in known}
        # yaml uses `delta` for the exposure-drop threshold; keep the field name
        if "delta" in flat:
            kwargs["delta"] = float(flat["delta"])
        kw = Mechanisms.from_dict(mechanisms or raw.get("mechanisms"))
        kwargs["mechanisms"] = kw
        kwargs.update(overrides or {})
        return cls(**kwargs)

    # ---- introspection ---------------------------------------------------
    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def digest(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, default=str)
        return hashlib.sha1(payload.encode()).hexdigest()[:12]

    def replace(self, mechanisms: Mechanisms | None = None, **kw: Any) -> "Params":
        if mechanisms is not None:
            kw["mechanisms"] = mechanisms
        return replace(self, **kw)

    def dump(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @property
    def exp_slug(self) -> str:
        return f"{self.adapter}_s{self.seed}_{self.digest()}"


def load_profiles(path: Path | None = None) -> dict[str, Any]:
    path = path or CONFIG_DIR / "profiles.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
