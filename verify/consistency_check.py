"""Print the consistency tables from the E3 run.

    python -m verify.consistency_check [runs/E3/consistency]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from adapters.cache import load_dataset
from control.params import Params
from experiments.run import Runner
from verify.consistency import run_checks


def main(argv: list[str]) -> int:
    cell = Path(argv[0]) if argv else Path("runs/E3/consistency")
    if not (cell / "snapshot.parquet").exists():
        raise SystemExit(f"{cell} has no snapshot; run `python -m experiments.run E3` first")
    params = Params.load()
    ds = load_dataset(params.adapter, params.path, seed=params.seed, max_events=params.max_events)
    ranker = Runner().ranker(ds, params)
    result = run_checks(cell, params, ds, ranker)

    print("field mismatch (online snapshot vs point-in-time rebuild)")
    rows = sorted(result["field_mismatch"]["fields"], key=lambda r: -r["mismatch_rate"])
    for row in rows[:8]:
        print(f"  {row['field']:<18} rate={row['mismatch_rate']:.4f} max|d|={row['max_abs_diff']:.3g}")
    print(f"  overall rate: {result['field_mismatch']['rate_overall']:.4f}")
    print(f"checker sensitivity (5% injected): {result['checker_sensitivity']['detected_rate']:.3f}")
    print(f"score drift: p50={result['score_drift']['p50']:.4g} p99={result['score_drift']['p99']:.4g}")
    print(
        "pit vs latest join: auc_pit={:.4f} auc_latest={:.4f} inflation={:+.4f}".format(
            result["pit_vs_latest"]["auc_pit"],
            result["pit_vs_latest"]["auc_latest"],
            result["pit_vs_latest"]["inflation"],
        )
    )
    print(f"asof audit: {result['asof_audit']['future_rows']} future rows of {result['asof_audit']['rows']}")
    print(f"leakage probe: {json.dumps(result['leakage_probe'], ensure_ascii=False)}")
    (cell.parent.parent / "consistency_check.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
