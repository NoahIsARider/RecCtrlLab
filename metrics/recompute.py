"""Recompute a run's metrics from its own parquet artefacts and diff them.

Usage:  python -m metrics.recompute E1
        python -m metrics.recompute runs/E1_xxx
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from control.params import Params
from metrics import engine
from replay.simulator import ReplayOutput

RUNS = Path("runs")
TOL = 1e-9


@dataclass
class Check:
    path: str
    before: Any
    after: Any

    @property
    def ok(self) -> bool:
        if isinstance(self.before, (int, float)) and isinstance(self.after, (int, float)):
            if self.before != self.before and self.after != self.after:  # both NaN
                return True
            return abs(float(self.before) - float(self.after)) <= TOL * max(1.0, abs(float(self.before)))
        return self.before == self.after


def load_output(run_dir: Path) -> ReplayOutput:
    def _read(name: str) -> pd.DataFrame:
        p = run_dir / name
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()

    requests = _read("requests.parquet")
    # Retrain count is derivable from the published model versions, so a
    # recompute does not have to trust meta written at replay time.
    n_retrains = (
        max(0, int(requests["model_ver"].nunique()) - 1) if "model_ver" in requests.columns else 0
    )
    return ReplayOutput(
        exp_id=run_dir.name,
        requests=requests,
        slots=_read("slots.parquet"),
        feedback=_read("feedback.parquet"),
        dispatch=_read("dispatch.parquet"),
        snapshot=_read("snapshot.parquet"),
        instructions=_read("instructions.parquet"),
        meta={"n_retrains": n_retrains},
    )


def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[key] = v
    return out


SKIP = ("engine.latency", "engine.throughput", "engine.dispatch", "meta", "span")


def recompute(run_dir: Path, write: bool = False) -> list[Check]:
    raw = json.loads((run_dir / "params.json").read_text(encoding="utf-8")) if (run_dir / "params.json").exists() else {}
    params = Params.load(overrides=_params_flat(run_dir), mechanisms=raw.get("mechanisms"))
    output = load_output(run_dir)
    before = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    after = engine.summarize(output, params, wall_seconds=0.0)
    a, b = flatten(before), flatten(after)
    checks = []
    for k in sorted(set(a) & set(b)):
        if any(k.startswith(s) for s in SKIP):
            continue
        checks.append(Check(k, a[k], b[k]))
    if write:
        (run_dir / "metrics.recomputed.json").write_text(
            json.dumps(after, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
        )
    return checks


def _params_flat(run_dir: Path) -> dict:
    path = run_dir / "params.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    flat = {}
    for key, val in data.items():
        if key == "mechanisms":
            continue
        flat[key] = val
    return flat


def _resolve(target: str) -> list[Path]:
    p = Path(target)
    if p.is_dir():
        return [p]
    direct = RUNS / target
    if direct.is_dir():
        # E1 and E5 now contain nested cells (repeats, geometry, audit rows).
        hits = sorted(path.parent for path in direct.rglob("metrics.json"))
    else:
        hits = sorted(RUNS.glob(f"{target}*"))
    if not hits:
        raise SystemExit(f"no run directory matches {target!r}")
    return [h for h in hits if (h / "metrics.json").exists()]


def main(argv: list[str]) -> int:
    targets = argv or ["E1"]
    bad = 0
    for target in targets:
        for run_dir in _resolve(target):
            checks = recompute(run_dir)
            failed = [c for c in checks if not c.ok]
            print(f"{run_dir}: {len(checks)} metrics, {len(failed)} mismatches")
            for c in failed[:10]:
                print(f"  {c.path}: {c.before} != {c.after}")
            bad += len(failed)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
