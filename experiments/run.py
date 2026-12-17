"""Experiment runner.

    python -m experiments.run E0 E1 E2 E3
    python experiments/run.py E1

Every cell writes its own directory under runs/ with params.json, metrics.json
and the parquet artefacts the numbers came from. Nothing here is allowed to
hold a number in memory that is not also on disk.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from adapters.cache import load_dataset
from adapters.schema import Dataset, time_split
from control.params import Mechanisms, Params
from metrics import engine
from replay.simulator import ReplayOutput, simulate, train_initial_ranker

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
REPORT = ROOT / "report"
SPECS = sorted((ROOT / "experiments").glob("E*.yaml"))


def load_spec(exp_id: str) -> dict[str, Any]:
    for path in SPECS:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if data.get("id") == exp_id:
            return data
    raise SystemExit(f"no spec for {exp_id}; have {[p.name for p in SPECS]}")


def slug(overrides: dict[str, Any]) -> str:
    if not overrides:
        return "default"
    parts = []
    for k, v in sorted(overrides.items()):
        if isinstance(v, float):
            v = f"{v:g}"
        parts.append(f"{k}={v}")
    return "_".join(parts).replace(" ", "")


class Runner:
    def __init__(self) -> None:
        self._datasets: dict[str, Dataset] = {}
        self._rankers: dict[str, Any] = {}

    def dataset(self, params: Params, **kw) -> Dataset:
        key = f"{params.adapter}:{params.seed}:{params.max_events}"
        if key not in self._datasets:
            self._datasets[key] = load_dataset(
                params.adapter, params.path, seed=params.seed, max_events=params.max_events, **kw
            )
        return self._datasets[key]

    def ranker(self, ds: Dataset, params: Params):
        key = f"{ds.name}:{params.seed}:{params.max_events}:{params.lgb_trees}"
        if key not in self._rankers:
            train_df, _ = time_split(ds.interactions, params.train_ratio)
            ids = set(train_df["request_id"].unique())
            reqs = [r for r in ds.requests() if r.request_id in ids]
            self._rankers[key] = train_initial_ranker(ds, params, reqs)
        return self._rankers[key]

    def cell(
        self,
        cell_dir: Path,
        params: Params,
        ds: Dataset,
        *,
        snapshot: bool = False,
        ranker=None,
        retrain_rounds: int = 60,
        max_retrains: int = 6,
    ) -> dict[str, Any]:
        rk = ranker if ranker is not None else self.ranker(ds, params)
        t0 = time.perf_counter()
        out: ReplayOutput = simulate(
            ds,
            params,
            exp_id=cell_dir.name,
            ranker=rk,
            collect_snapshot=snapshot,
            retrain_rounds=retrain_rounds,
            max_retrains=max_retrains,
        )
        wall = time.perf_counter() - t0
        metrics = engine.summarize(out, params, wall_seconds=wall)
        engine.write_run(cell_dir, out, params, metrics)
        return metrics


def _summary_row(cell: str, m: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    off, ctl, eng = m["offline"], m["control"], m["engine"]
    return {
        "cell": cell,
        "blk_ttl": m["control"]["params"]["blk_ttl"],
        "diff_topk": m["control"]["params"]["diff_topk"],
        "diff_theta": m["control"]["params"]["diff_theta"],
        "penalty_lambda": m["control"]["params"]["penalty_lambda"],
        "sweep_direct": ctl["sweep"]["direct"],
        "sweep_diffuse": ctl["sweep"]["diffuse"],
        "sweep_total": ctl["sweep"]["total"],
        "l_effect_requests": ctl["l_effect"]["median_lag"],
        "l_effect_censored": ctl["l_effect"]["censoring_rate"],
        "cdr_content": ctl["cdr"]["content"],
        "cdr_experience": ctl["cdr"]["experience_loss"],
        "auc": off["auc"],
        "gauc": off["gauc"],
        "ndcg_shown@10": off["ndcg_shown@10"],
        "ece": off["ece"],
        "p99_ms": eng["latency"].get("total_ms", {}).get("p99", 0.0),
        "control_write_p99_ms": eng["latency"].get("control_write", {}).get("p99", 0.0),
        "dispatch_p99_ms": eng["dispatch"].get("p99_ms", 0.0),
        "n_events": ctl["sweep"]["n_events"],
        **{f"override_{k}": v for k, v in overrides.items()},
    }


def _recall_diagnostic(ds: Dataset, params: Params, sample: int = 400) -> dict[str, Any]:
    """Full-catalogue recall quality, measured apart from the replayed candidate pool."""
    import numpy as np

    from serving.recall import Recaller

    train_df, test_df = time_split(ds.interactions, params.train_ratio)
    recaller = Recaller(ds.items, train_df)
    history = (
        train_df[train_df["is_click"] == 1].groupby("user_id")["item_id"].apply(list).to_dict()
    )
    kick = test_df[test_df["is_click"] == 1]
    if kick.empty:
        return {"n": 0, "recall_at_k": 0.0, "k": params.n_candidates}
    rng = np.random.default_rng(params.seed)
    picks = rng.choice(kick["request_id"].unique(), size=min(sample, kick["request_id"].nunique()), replace=False)
    hit = tot = 0
    for rid in picks:
        g = kick[kick["request_id"] == rid]
        pos = set(g["item_id"])
        got = {h.item_id for h in recaller.recall(history.get(g["user_id"].iloc[0], []), params.n_candidates)}
        hit += len(got & pos)
        tot += len(pos)
    return {"n": int(len(picks)), "recall_at_k": hit / tot if tot else 0.0, "k": params.n_candidates}


def run_e0(runner: Runner, spec: dict[str, Any]) -> pd.DataFrame:
    params = Params.load(overrides=spec.get("overrides"), mechanisms=spec.get("mechanisms"))
    ds = runner.dataset(params)
    ranker = runner.ranker(ds, params)
    cell_dir = RUNS / "E0" / "baseline"
    m = runner.cell(cell_dir, params, ds, snapshot=True, ranker=ranker)
    rows = [_summary_row("baseline", m, {})]

    # buffered dispatch variant: same policy, timeout/session-end flush instead of
    # event-driven. Reported separately because it changes the latency picture.
    buffered = params.replace(dispatch_mode="buffered", max_requests=min(600, params.max_requests))
    bm = runner.cell(RUNS / "E0" / "dispatch_buffered", buffered, ds, ranker=ranker)
    diagnostics = {
        "recall": _recall_diagnostic(ds, params),
        "dispatch_event": m["engine"]["dispatch"],
        "dispatch_buffered": bm["engine"]["dispatch"],
        "latency": m["engine"]["latency"],
        "span": m["engine"]["span"],
    }
    (REPORT / "E0_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    rows.append(_summary_row("dispatch_buffered", bm, {"dispatch_mode": "buffered"}))

    for name in spec.get("calibration", []) or []:
        path = {
            "movielens": "data/ml-25m",
            "mind_small": "data/MINDsmall_train",
            "qilin": "data/qilin",
        }.get(name, f"data/{name}")
        try:
            cal_ds = runner.dataset(params.replace(adapter=name, path=path))
            # Same dataset, same ranker, one cell with the rule layer on: a
            # ranking baseline must still rank after the control plane moves.
            variants = [
                ("", params.mechanisms),
                ("_rule", params.mechanisms.replace(rule_block=True)),
            ]
            for suffix, mech in variants:
                cal_params = params.replace(
                    adapter=name,
                    path=path,
                    max_requests=min(1200, params.max_requests),
                    mechanisms=mech,
                )
                cell_name = f"calib_{name}{suffix}"
                cm = runner.cell(RUNS / "E0" / cell_name, cal_params, cal_ds)
                rows.append(_summary_row(cell_name, cm, {"adapter": name, "control": suffix or "off"}))
        except (FileNotFoundError, ValueError) as exc:
            rows.append({"cell": f"calib_{name}", "note": f"skipped: {type(exc).__name__}: {exc}"})
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "E0_summary.csv", index=False)
    return df


def run_e1(runner: Runner, spec: dict[str, Any]) -> pd.DataFrame:
    base_params = Params.load(overrides=spec.get("overrides"), mechanisms=spec.get("mechanisms"))
    ds = runner.dataset(base_params)
    ranker = runner.ranker(ds, base_params)  # one model for every cell: same base
    grid: dict[str, list] = spec.get("grid", {})
    defaults = {k: getattr(base_params, k) for k in grid}

    cells: list[tuple[str, dict[str, Any]]] = []
    for param, values in grid.items():
        for v in values:
            if v == defaults[param]:
                continue
            cells.append((f"{param}_{v}", {param: v}))
    cells.append(("reference", {}))
    for i, combo in enumerate(spec.get("combos", []) or []):
        cells.append((f"combo_{i}", dict(combo)))

    rows = []
    for name, overrides in cells:
        params = base_params.replace(**overrides)
        m = runner.cell(RUNS / "E1" / name, params, ds, ranker=ranker)
        rows.append(_summary_row(name, m, overrides))
        print(f"  E1/{name}: sweep={m['control']['sweep']['total']} cdr={m['control']['cdr']['content']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "E1_summary.csv", index=False)

    _e1_sensitivity(runner, spec, base_params, ds, ranker)
    _e1_repeats(runner, spec, base_params)
    _e1_theta_geometry(runner, spec, base_params)
    return df


def _e1_sensitivity(runner: Runner, spec: dict[str, Any], params: Params, ds: Dataset, ranker) -> pd.DataFrame:
    from metrics import control as ctl

    ref_dir = RUNS / "E1" / "reference"
    if not (ref_dir / "slots.parquet").exists():
        return pd.DataFrame()
    slots = pd.read_parquet(ref_dir / "slots.parquet")
    requests = pd.read_parquet(ref_dir / "requests.parquet")
    feedback = pd.read_parquet(ref_dir / "feedback.parquet")
    rows = []
    sens = spec.get("sensitivity", {}) or {}
    for W in sens.get("W", [params.W]):
        for d in sens.get("delta", [params.delta]):
            res = ctl.l_effect(slots, requests, feedback, W=W, delta=d, T_max=params.T_max, baseline_window=params.baseline_window)
            rows.append(
                {
                    "W": W,
                    "delta": d,
                    "median_lag": res["median_lag"],
                    "median_lag_ms": res["median_lag_ms"],
                    "censoring_rate": res["censoring_rate"],
                    "measured": len(res["lags"]),
                    "n_events": res["n_events"],
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "E1_sensitivity.csv", index=False)
    return df


def _e1_named_cells(spec: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    cells: list[tuple[str, dict[str, Any]]] = [("reference", {})]
    cells.extend((f"combo_{i}", dict(combo)) for i, combo in enumerate(spec.get("combos", []) or []))
    return cells


def _e1_repeats(runner: Runner, spec: dict[str, Any], base_params: Params) -> pd.DataFrame:
    """Report seed variance on the reference and combo cells (not the full grid)."""
    seeds = spec.get("repeat_seeds") or list(
        range(base_params.seed, base_params.seed + int(spec.get("repeats", 1)))
    )
    wanted = set(spec.get("repeat_cells") or [])
    if len(seeds) < 2 or not wanted:
        return pd.DataFrame()
    named = _e1_named_cells(spec)
    overrides_by_cell = dict(named)
    summary_path = REPORT / "E1_summary.csv"
    canonical = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for name, _ in named:
        if name not in wanted:
            continue
        overrides = overrides_by_cell[name]
        if not canonical.empty and name in set(canonical.get("cell", [])):
            row = canonical[canonical["cell"] == name].iloc[0].to_dict()
            row["cell"] = name
            row["seed"] = base_params.seed
            rows.append(row)
        for seed in seeds:
            if seed == base_params.seed:
                continue
            params = base_params.replace(seed=seed, **overrides)
            ds = runner.dataset(params)
            ranker = runner.ranker(ds, params)
            m = runner.cell(RUNS / "E1" / "repeats" / f"{name}_s{seed}", params, ds, ranker=ranker)
            row = _summary_row(name, m, overrides)
            row["seed"] = seed
            rows.append(row)
    raw = pd.DataFrame(rows)
    if raw.empty:
        return raw
    raw.to_csv(REPORT / "E1_repeats_raw.csv", index=False)
    metrics = ["sweep_total", "cdr_content", "l_effect_requests", "auc", "gauc", "p99_ms"]
    agg_rows = []
    for name, group in raw.groupby("cell", sort=False):
        rec: dict[str, Any] = {"cell": name, "n_seeds": int(group["seed"].nunique())}
        for metric in metrics:
            rec[f"{metric}_mean"] = float(group[metric].mean())
            rec[f"{metric}_std"] = float(group[metric].std(ddof=0))
        agg_rows.append(rec)
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(REPORT / "E1_repeats.csv", index=False)
    return agg


def _e1_theta_geometry(runner: Runner, spec: dict[str, Any], base_params: Params) -> pd.DataFrame:
    """Theta sweep on embeddings where the threshold is not vacuous."""
    cfg = spec.get("theta_geometry") or {}
    thetas = cfg.get("thetas") or []
    if not thetas:
        return pd.DataFrame()
    params0 = base_params.replace(adapter=cfg.get("adapter", "synthetic_hard"), path=cfg.get("path", "data"))
    ds = runner.dataset(params0)
    ranker = runner.ranker(ds, params0)
    rows = []
    for theta in thetas:
        params = params0.replace(diff_theta=float(theta))
        cell_name = f"theta_{theta:g}"
        m = runner.cell(RUNS / "E1" / "geometry" / cell_name, params, ds, ranker=ranker)
        row = _summary_row(f"hard_{cell_name}", m, {"diff_theta": theta})
        row["adapter"] = params.adapter
        rows.append(row)
        print(f"  E1/geometry/{cell_name}: sweep={m['control']['sweep']['total']}")
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "E1_theta_geometry.csv", index=False)
    return df


def run_e2(runner: Runner, spec: dict[str, Any]) -> pd.DataFrame:
    base_params = Params.load(overrides=spec.get("overrides"))
    ds = runner.dataset(base_params)
    ranker = runner.ranker(ds, base_params)
    rows = []
    base_metrics = None
    for row in spec["rows"]:
        mech = Mechanisms.from_dict(row["mechanisms"])
        params = base_params.replace(mechanisms=mech)
        m = runner.cell(RUNS / "E2" / row["name"], params, ds, ranker=ranker)
        if row["name"] == "base":
            base_metrics = m
        rows.append(
            {
                "row": row["name"],
                "rule_block": int(mech.rule_block),
                "realtime_feat": int(mech.realtime_feat),
                "periodic_retrain": int(mech.periodic_retrain),
                "llm_delta": int(mech.llm_delta),
                "gauc": m["offline"]["gauc"],
                "auc": m["offline"]["auc"],
                "ndcg_shown@10": m["offline"]["ndcg_shown@10"],
                "sweep_total": m["control"]["sweep"]["total"],
                "l_effect_requests": m["control"]["l_effect"]["median_lag"],
                "l_effect_censored": m["control"]["l_effect"]["censoring_rate"],
                "cdr_content": m["control"]["cdr"]["content"],
                "cdr_experience": m["control"]["cdr"]["experience_loss"],
                "p99_ms": m["engine"]["latency"].get("total_ms", {}).get("p99", 0.0),
                "dispatch_p99_ms": m["engine"]["dispatch"].get("p99_ms", 0.0),
                "n_retrains": m["engine"]["n_retrains"],
            }
        )
        print(f"  E2/{row['name']}: gauc={m['offline']['gauc']:.4f} sweep={m['control']['sweep']['total']}")
    df = pd.DataFrame(rows)
    if base_metrics is not None:
        base_gauc = base_metrics["offline"]["gauc"]
        base_lag = base_metrics["control"]["l_effect"]["median_lag"]
        base_cdr = base_metrics["control"]["cdr"]["content"]
        base_p99 = base_metrics["engine"]["latency"].get("total_ms", {}).get("p99", 0.0)
        df["d_gauc"] = df["gauc"] - base_gauc
        df["d_l_effect"] = df["l_effect_requests"].apply(
            lambda v: (v - base_lag) if (pd.notna(v) and base_lag is not None) else None
        )
        df["d_cdr"] = df["cdr_content"] - base_cdr
        df["d_p99"] = df["p99_ms"] - base_p99
        # interaction: combined row vs the sum of its single-layer deltas
        single = df.set_index("row")
        if {"plus_rule", "plus_retrain", "rule_plus_retrain"} <= set(single.index):
            additive = single.loc["plus_rule", "d_gauc"] + single.loc["plus_retrain", "d_gauc"]
            df.loc[df["row"] == "rule_plus_retrain", "interaction_gauc"] = (
                single.loc["rule_plus_retrain", "d_gauc"] - additive
            )
    df.to_csv(REPORT / "E2_ablation.csv", index=False)
    return df


def run_e3(runner: Runner, spec: dict[str, Any]) -> dict[str, Any]:
    from verify.consistency import run_checks

    params = Params.load(overrides=spec.get("overrides"), mechanisms=spec.get("mechanisms"))
    ds = runner.dataset(params)
    ranker = runner.ranker(ds, params)
    cell_dir = RUNS / "E3" / "consistency"
    m = runner.cell(cell_dir, params, ds, snapshot=True, ranker=ranker)
    checks = run_checks(cell_dir, params, ds, ranker)
    payload = {
        "exp_id": "E3",
        "params_digest": params.digest(),
        "baseline": {
            "auc": m["offline"]["auc"],
            "gauc": m["offline"]["gauc"],
            "ndcg_shown@10": m["offline"]["ndcg_shown@10"],
        },
        **checks,
    }
    (REPORT / "E3_consistency.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    return payload


def run_e4(runner: Runner, spec: dict[str, Any]) -> dict[str, Any]:
    from llm.parser import evaluate, make_parser

    params = Params.load(overrides=spec.get("overrides"), mechanisms=spec.get("mechanisms"))
    ds = runner.dataset(params)
    ranker = runner.ranker(ds, params)
    parser = make_parser("rule")
    eval_path = ROOT / spec.get("eval_set", "llm/eval_set.jsonl")
    parse_quality = evaluate(parser, eval_path)

    cell_dir = RUNS / "E4" / "demo"
    m = runner.cell(cell_dir, params, ds, snapshot=True, ranker=ranker)
    ins_path = cell_dir / "instructions.parquet"
    n_deltas = 0
    if ins_path.exists():
        ins = pd.read_parquet(ins_path)
        n_deltas = int((ins["status"] == "applied").sum())
    payload = {
        "exp_id": "E4",
        "parser": parse_quality,
        "deltas_applied": n_deltas,
        "boundary": "single turn, delta only, no dialogue, no generated recommendation text",
        "delta_effective": {
            "sweep_total": m["control"]["sweep"]["total"],
            "reasons": m["control"]["reasons"],
        },
        "replay": {"auc": m["offline"]["auc"], "gauc": m["offline"]["gauc"]},
    }
    (REPORT / "E4_llm_delta.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    return payload


def run_e5(runner: Runner, spec: dict[str, Any]) -> dict[str, Any]:
    """Audit the E2 retrain jump: forward holdout + shuffled labels.

    The forward cell freezes the ranker before the last 25% of replayed
    requests, so its holdout AUC/GAUC cannot include a training sample. The
    shuffled cell keeps the same time boundary and features but permutes only
    the labels handed to LightGBM. Both are audits, not core ablations: the
    seven-row E2 table stays untouched.
    """
    base_params = Params.load(overrides=spec.get("overrides"), mechanisms=spec.get("mechanisms"))
    ds = runner.dataset(base_params)
    ranker = runner.ranker(ds, base_params)
    rows: list[dict[str, Any]] = []
    for row in spec["rows"]:
        mech = base_params.mechanisms.replace(**(row.get("mechanisms") or {}))
        params = base_params.replace(mechanisms=mech, **(row.get("overrides") or {}))
        cell_dir = RUNS / "E5" / row["name"]
        m = runner.cell(cell_dir, params, ds, ranker=ranker)
        audit = m["meta"].get("retrain_audit", {})

        slots = pd.read_parquet(cell_dir / "slots.parquet")
        requests = pd.read_parquet(cell_dir / "requests.parquet")
        cutoff = audit.get("holdout_start_ts")
        if cutoff is None:
            hold_slots, hold_requests = slots, requests
        else:
            hold_slots = slots[slots["ts"] >= cutoff]
            hold_requests = requests[requests["ts"] >= cutoff]
        hold_out = ReplayOutput(
            exp_id=cell_dir.name,
            requests=hold_requests.reset_index(drop=True),
            slots=hold_slots.reset_index(drop=True),
            feedback=pd.DataFrame(),
            dispatch=pd.DataFrame(),
            snapshot=pd.DataFrame(),
            instructions=pd.DataFrame(),
            meta=m["meta"],
        )
        hold_off = engine.offline_block(hold_out, params)
        (cell_dir / "metrics_holdout.json").write_text(
            json.dumps({"audit": audit, "offline": hold_off}, indent=2, ensure_ascii=False, default=float),
            encoding="utf-8",
        )
        rows.append(
            {
                "row": row["name"],
                "label_mode": params.retrain_label_mode,
                "retrain_fraction": params.retrain_holdout_fraction,
                "n_retrains": m["engine"]["n_retrains"],
                "n_train_replay_requests": audit.get("n_train_replay_requests"),
                "n_holdout_requests": audit.get("n_holdout_requests"),
                "shuffled_batches": audit.get("shuffled_labels_applied", 0),
                "full_auc": m["offline"]["auc"],
                "full_gauc": m["offline"]["gauc"],
                "holdout_auc": hold_off["auc"],
                "holdout_gauc": hold_off["gauc"],
                "holdout_ndcg@10": hold_off["ndcg_shown@10"],
            }
        )
        print(
            f"  E5/{row['name']}: full_gauc={m['offline']['gauc']:.4f} "
            f"holdout_gauc={hold_off['gauc']:.4f} shuffled={audit.get('shuffled_labels_applied', 0)}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "E5_retrain_audit.csv", index=False)
    by = {r["row"]: r for r in rows}
    base_hold = by.get("base_forward", {}).get("holdout_gauc")
    real = by.get("retrain_forward", {})
    shuffled = by.get("retrain_forward_shuffled", {})
    full = by.get("retrain_full_in_sample", {})
    forward_gain = (
        real.get("holdout_gauc") - base_hold if base_hold is not None and "holdout_gauc" in real else None
    )
    shuffled_gain = (
        shuffled.get("holdout_gauc") - base_hold
        if base_hold is not None and "holdout_gauc" in shuffled
        else None
    )
    in_sample_gain = (
        full.get("holdout_gauc") - base_hold
        if base_hold is not None and "holdout_gauc" in full
        else None
    )
    if forward_gain is None:
        verdict = "audit incomplete: missing forward-holdout rows"
    elif forward_gain > 0.02 and (shuffled_gain is None or shuffled_gain < forward_gain / 2):
        verdict = (
            "retraining gain survives a strict forward holdout and depends on real labels; "
            "the synthetic generator is stationary, so this is not an online-learning claim"
        )
    elif in_sample_gain is not None and in_sample_gain > 0.05 and forward_gain < 0.02:
        verdict = (
            "retraining gain is mostly in-sample memorisation; do not quote the E2 number "
            "as an out-of-sample result"
        )
    else:
        verdict = "mixed evidence: read the full table before quoting a retraining gain"
    payload = {
        "exp_id": "E5",
        "design": "time-ordered prefix for retraining; the last 25% is scored only; labels shuffled in one control",
        "forward_gain_gauc": forward_gain,
        "shuffled_gain_gauc": shuffled_gain,
        "in_sample_gain_gauc": in_sample_gain,
        "verdict": verdict,
        "rows": rows,
    }
    (REPORT / "E5_retrain_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    return payload


def run(exp_id: str, runner: Runner | None = None) -> Any:
    runner = runner or Runner()
    spec = load_spec(exp_id)
    RUNS.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    print(f"[{exp_id}] {spec.get('title', '')}")
    fn = {
        "E0": run_e0,
        "E1": run_e1,
        "E2": run_e2,
        "E3": run_e3,
        "E4": run_e4,
        "E5": run_e5,
    }[exp_id]
    return fn(runner, spec)


def main(argv: list[str]) -> int:
    targets = argv or ["E0"]
    for exp_id in targets:
        run(exp_id)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
