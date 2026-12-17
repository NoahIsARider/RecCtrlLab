"""Standalone leakage probe: run the time-shift test without re-running E3.

    python -m verify.leakage_probe [runs/E3/consistency]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from adapters.cache import load_dataset
from adapters.schema import Request
from control.params import Params
from experiments.run import Runner
from features.compute import FeatureConfig
from features.pit_join import build_samples
from metrics.offline import auc


def main(argv: list[str]) -> int:
    cell = Path(argv[0]) if argv else Path("runs/E3/consistency")
    if not cell.exists():
        raise SystemExit(f"{cell} not found; run `python -m experiments.run E3` first")
    params = Params.load()
    ds = load_dataset(params.adapter, params.path, seed=params.seed, max_events=params.max_events)
    ranker = Runner().ranker(ds, params)
    snap = pd.read_parquet(cell / "snapshot.parquet")
    ids = set(snap["request_id"].unique())
    base = [r for r in ds.requests() if r.request_id in ids]
    cfg = FeatureConfig(context_window_s=int(params.context_window))

    out = {}
    for name, shift in (("point_in_time", 0), ("plus_1h", 3600), ("plus_1d", 86400)):
        reqs = [
            Request(r.request_id, r.user_id, r.ts + shift * 1000, r.items, r.clicks, r.feedback, r.is_rand)
            for r in base
        ]
        samples = build_samples(ds.interactions, ds.items, reqs, cfg=cfg, realtime=True, mode="pit")
        out[name] = auc(samples["label"].to_numpy(), ranker.predict(samples))
        print(f"{name}: AUC {out[name]:.4f}")
    delta = out["point_in_time"] - out["plus_1d"]
    print(f"AUC change from 1d future features: {out['plus_1d'] - out['point_in_time']:+.4f}")
    print("verdict:", "no material leak" if abs(out["plus_1d"] - out["point_in_time"]) < 0.01 else "future information is usable")
    (cell / "leakage_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
