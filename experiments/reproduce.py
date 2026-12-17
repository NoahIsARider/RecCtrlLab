"""Reproduce every number in the report, in order.

    python -m experiments.reproduce
    python -m experiments.reproduce --skip-e4
"""

from __future__ import annotations

import sys
import time

from experiments.report import build
from experiments.run import Runner, run


def main(argv: list[str]) -> int:
    exp_ids = ["E0", "E1", "E2", "E3", "E5"]
    if "--skip-e4" not in argv:
        exp_ids.append("E4")
    runner = Runner()
    t0 = time.perf_counter()
    for exp_id in exp_ids:
        start = time.perf_counter()
        run(exp_id, runner)
        print(f"  {exp_id} done in {time.perf_counter() - start:.1f}s")
    path = build()
    print(f"report: {path}")
    print(f"total: {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
