"""Report generation: figures + tables from the artefacts under runs/.

Nothing here re-runs a model. If a number is missing it is because the run that
should have produced it was not executed, and the report says so.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
REPORT = ROOT / "report"

INK = "#1a1a1a"
BORDER = "#d8d8d8"
ACCENT = "#0b5cad"
WARN = "#a12a1f"


def _style(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BORDER)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK, labelsize=8, length=2)
    ax.grid(False)
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=INK)


def _place_labels(fig, ax, xs, ys, labels, avoid=None, fontsize=6, point_r=3.5) -> None:
    """Greedy point-label placement: try offsets until the text box overlaps nothing."""
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    if avoid is not None:
        boxes.append(avoid.get_window_extent(renderer).expanded(1.08, 1.25))
    axbb = ax.get_window_extent(renderer).expanded(0.98, 0.98)
    for px, py in ax.transData.transform(list(zip(xs, ys))):
        boxes.append(Bbox.from_extents(px - point_r, py - point_r, px + point_r, py + point_r))
    offsets = [
        (4, 3), (4, -9), (-4, 3), (-4, -9), (9, 10), (9, -16), (-9, 10), (-9, -16),
        (16, 3), (16, -9), (-16, 3), (-16, -9), (4, 18), (4, -24), (-4, 18), (-4, -24),
        (22, 14), (22, -20), (-22, 14), (-22, -20),
    ]
    for x, y, lab in sorted(zip(xs, ys, labels), key=lambda t: (-t[1], t[0])):
        placed = False
        for dx, dy in offsets:
            ann = ax.annotate(
                lab, (x, y), fontsize=fontsize, color=INK,
                xytext=(dx, dy), textcoords="offset points",
                ha="left" if dx >= 0 else "right", va="center",
                arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.5, shrinkA=1.5, shrinkB=2.5),
            )
            fig.canvas.draw()
            bb = Text.get_window_extent(ann, renderer).expanded(1.04, 1.12)
            inside = bb.x0 >= axbb.x0 and bb.x1 <= axbb.x1 and bb.y0 >= axbb.y0 and bb.y1 <= axbb.y1
            if inside and not any(bb.overlaps(b) for b in boxes):
                boxes.append(bb)
                placed = True
                break
            ann.remove()
        if not placed:
            ann = ax.annotate(lab, (x, y), fontsize=fontsize, color=INK, xytext=(4, 3), textcoords="offset points")
            fig.canvas.draw()
            boxes.append(Text.get_window_extent(ann, renderer).expanded(1.04, 1.12))


def fig_tradeoff(df: pd.DataFrame, params_label: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=160)
    d = df.dropna(subset=["cdr_content", "sweep_total"])
    ax.scatter(d["cdr_content"], d["sweep_total"], s=18, color=ACCENT, edgecolor="none", label="grid cell")
    ref = d[d["cell"] == "reference"]
    if len(ref):
        ax.scatter(ref["cdr_content"], ref["sweep_total"], s=60, facecolor="none", edgecolor=WARN, label="reference cell")
    _style(ax, "Suppression volume vs collateral damage", "CDR_content (proxy)", "Sweep(T) slots")
    ax.set_ylim(0, d["sweep_total"].max() * 1.12)
    leg = ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    _place_labels(fig, ax, d["cdr_content"].tolist(), d["sweep_total"].tolist(), d["cell"].tolist(), avoid=leg, point_r=7.0)
    fig.text(0.012, 0.012, params_label, fontsize=7, color=INK)
    path = REPORT / "fig1_tradeoff.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_latency(df: pd.DataFrame, params_label: str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), dpi=160, sharey=True)
    for ax, key, label in ((axes[0], "diff_theta", "theta"), (axes[1], "diff_topk", "TopK")):
        d = df.dropna(subset=[key, "l_effect_requests"])
        if d.empty:
            _style(ax, f"L_effect vs {label} (no measured events)", label, "requests")
            continue
        grouped = d.groupby(key)["l_effect_requests"].median()
        ax.plot(grouped.index.astype(float), grouped.to_numpy(), marker="o", ms=3, lw=1.0, color=ACCENT)
        _style(ax, f"L_effect vs {label}", label, "median requests to effect")
    fig.suptitle(params_label, fontsize=8, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = REPORT / "fig2_l_effect.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_dispatch(diag: dict) -> Path:
    """Event-driven dispatch happens at event time by construction in replay; the
    buffered path is the one with a measurable delay distribution."""
    fig, ax = plt.subplots(figsize=(6.0, 3.0), dpi=160)
    buffered = diag.get("dispatch_buffered") or {}
    labels = ["buffered p50", "buffered p99", "control write p99"]
    values = [
        buffered.get("p50_ms", 0.0),
        buffered.get("p99_ms", 0.0),
        (diag.get("latency", {}).get("control_write", {}) or {}).get("p99", 0.0),
    ]
    colors = [ACCENT, WARN, INK]
    ax.bar(labels, values, color=colors, width=0.5)
    for i, v in enumerate(values):
        ax.annotate(f"{v:,.3f} ms" if v < 1 else f"{v:,.0f} ms", (i, v), fontsize=7, color=INK,
                    xytext=(0, 2), textcoords="offset points", ha="center")
    ax.set_yscale("symlog")
    _style(ax, "Dispatch delay: buffered path vs control write", "", "ms, log scale")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.012, 0.012, "event-driven dispatch applies at event time (0 ms in replay)", fontsize=6.5, color=INK)
    path = REPORT / "fig3_dispatch.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_sensitivity(path_csv: Path) -> Path | None:
    if not path_csv.exists():
        return None
    df = pd.read_csv(path_csv)
    if df.empty:
        return None
    pv = df.pivot_table(index="W", columns="delta", values="median_lag", aggfunc="median")
    fig, ax = plt.subplots(figsize=(4.4, 2.6), dpi=160)
    im = ax.imshow(pv.to_numpy(dtype=float), cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(pv.columns)), [f"{c:g}" for c in pv.columns])
    ax.set_yticks(range(len(pv.index)), [f"{i:g}" for i in pv.index])
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            val = pv.to_numpy()[i, j]
            ink = "white" if (not np.isnan(val) and val > np.nanmax(pv.to_numpy()) * 0.62) else INK
            ax.text(j, i, "n/a" if np.isnan(val) else f"{val:.1f}", ha="center", va="center", fontsize=7, color=ink)
    _style(ax, "W / delta sensitivity: median L_effect (requests)", "delta", "W")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=6)
    fig.tight_layout()
    path = REPORT / "fig4_sensitivity.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_ablation(path_csv: Path) -> Path | None:
    if not path_csv.exists():
        return None
    df = pd.read_csv(path_csv)
    if df.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=160)
    names = df["row"].tolist()
    y = np.arange(len(names))
    axes[0].barh(y, df["d_gauc"].fillna(0.0), color=ACCENT, height=0.55)
    axes[0].set_yticks(y, names, fontsize=7)
    axes[0].axvline(0, color=BORDER, lw=0.8)
    _style(axes[0], "ΔGAUC vs base", "", "")
    axes[1].barh(y, df["sweep_total"], color=INK, height=0.55)
    axes[1].set_yticks(y, [""] * len(y))
    _style(axes[1], "Sweep(T) slots", "", "")
    fig.tight_layout()
    path = REPORT / "fig5_ablation.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}", max_rows: int = 40) -> str:
    if df.empty:
        return "_no rows_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.head(max_rows).iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                if np.isnan(v):
                    cells.append("n/a")
                elif c in {"l_effect_requests", "sweep_total", "sweep_direct", "sweep_diffuse", "n_events"}:
                    cells.append(f"{v:g}")
                else:
                    cells.append(floatfmt.format(v))
            else:
                cells.append("" if v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build() -> Path:
    REPORT.mkdir(exist_ok=True)
    parts: list[str] = []
    figs: list[Path] = []

    e0 = REPORT / "E0_summary.csv"
    e1 = REPORT / "E1_summary.csv"
    e2 = REPORT / "E2_ablation.csv"
    diag_path = REPORT / "E0_diagnostics.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else {}

    params_label = ""
    ref_params = RUNS / "E1" / "reference" / "params.json"
    if ref_params.exists():
        p = json.loads(ref_params.read_text(encoding="utf-8"))
        params_label = f"ttl={int(p['blk_ttl'])}s topk={p['diff_topk']} theta={p['diff_theta']} lambda={p['penalty_lambda']}"

    if e1.exists():
        df = pd.read_csv(e1)
        figs.append(fig_tradeoff(df, params_label))
        figs.append(fig_latency(df, params_label))
        parts.append("## E1 suppression / damage frontier\n\n" + _md_table(df))
    repeats = REPORT / "E1_repeats.csv"
    if repeats.exists():
        parts.append(
            "## E1 seed variance (reference and combo cells)\n\n"
            + _md_table(pd.read_csv(repeats))
            + "\nThe parameter grid remains a single-seed screen; only the reference and combo cells are repeated."
        )
    geometry = REPORT / "E1_theta_geometry.csv"
    if geometry.exists():
        parts.append(
            "## E1 theta geometry audit (harder embeddings)\n\n"
            + _md_table(pd.read_csv(geometry))
            + "\nOn the default synthetic embeddings the theta sweep is non-binding at TopK=50. "
            "These cells use `synthetic_hard` (closer category centroids) so the threshold changes the diffusion set."
        )
    if diag:
        figs.append(fig_dispatch(diag))
        recall = diag.get("recall", {})
        parts.append(
            "## E0 baseline diagnostics\n\n"
            + _md_table(
                pd.DataFrame(
                    [
                        {"item": "recall@%s (full catalogue)" % recall.get("k", 200), "value": recall.get("recall_at_k", 0.0)},
                        {"item": "dispatch p99, event-driven (ms)", "value": diag.get("dispatch_event", {}).get("p99_ms", 0.0)},
                        {"item": "dispatch p99, buffered (ms)", "value": diag.get("dispatch_buffered", {}).get("p99_ms", 0.0)},
                        {"item": "recommend p99 (ms)", "value": diag.get("latency", {}).get("total_ms", {}).get("p99", 0.0)},
                        {"item": "replay span (days)", "value": diag.get("span", {}).get("span_days", 0.0)},
                    ]
                )
            )
        )
    cal = pd.DataFrame()
    if e0.exists():
        e0_df = pd.read_csv(e0)
        cal = e0_df[e0_df["cell"].astype(str).str.startswith("calib_")]
    if not cal.empty:
        cols = [c for c in ["cell", "auc", "gauc", "ndcg_shown@10", "p99_ms", "note"] if c in cal.columns]
        section = "## E0 ranking baseline calibration\n\n" + _md_table(cal[cols])
        for name in ("movielens", "mind_small"):
            base = cal[cal["cell"] == f"calib_{name}"]
            ruled = cal[cal["cell"] == f"calib_{name}_rule"]
            if len(base) and len(ruled):
                delta = float(ruled.iloc[0]["gauc"]) - float(base.iloc[0]["gauc"])
                section += f"\n{name}: control-on minus control-off GAUC = {delta:+.6f}\n"
        parts.append(section)

    sens = fig_sensitivity(REPORT / "E1_sensitivity.csv")
    if sens:
        figs.append(sens)
        parts.append("## E1 W / delta sensitivity\n\n" + _md_table(pd.read_csv(REPORT / "E1_sensitivity.csv")))
    if e2.exists():
        ab = fig_ablation(e2)
        if ab:
            figs.append(ab)
        parts.append("## E2 four-mechanism ablation\n\n" + _md_table(pd.read_csv(e2)))

    e5_csv = REPORT / "E5_retrain_audit.csv"
    e5_json = REPORT / "E5_retrain_audit.json"
    if e5_csv.exists():
        section = "## E5 retrain audit: forward holdout and shuffled labels\n\n" + _md_table(
            pd.read_csv(e5_csv)
        )
        if e5_json.exists():
            audit = json.loads(e5_json.read_text(encoding="utf-8"))
            section += "\n" + "\n".join(
                [
                    f"forward-holdout GAUC gain: {audit.get('forward_gain_gauc')}",
                    f"shuffled-label GAUC gain: {audit.get('shuffled_gain_gauc')}",
                    f"in-sample GAUC gain: {audit.get('in_sample_gain_gauc')}",
                    f"verdict: {audit.get('verdict')}",
                ]
            )
        parts.append(section)

    e3_path = REPORT / "E3_consistency.json"
    if e3_path.exists():
        e3 = json.loads(e3_path.read_text(encoding="utf-8"))
        fields = pd.DataFrame(e3["field_mismatch"]["fields"]).sort_values("mismatch_rate", ascending=False)
        parts.append(
            "## E3 training-serving consistency\n\n"
            + _md_table(
                pd.DataFrame(
                    [
                        {"check": "field mismatch rate (snapshot vs pit rebuild)", "value": e3["field_mismatch"]["rate_overall"]},
                        {"check": "checker sensitivity (5% injected)", "value": e3["checker_sensitivity"]["detected_rate"]},
                        {"check": "score drift p99", "value": e3["score_drift"]["p99"]},
                        {"check": "AUC pit join", "value": e3["pit_vs_latest"]["auc_pit"]},
                        {"check": "AUC latest join", "value": e3["pit_vs_latest"]["auc_latest"]},
                        {"check": "AUC inflation from leaking join", "value": e3["pit_vs_latest"]["inflation"]},
                        {"check": "ASOF future rows", "value": e3["asof_audit"]["future_rows"]},
                    ]
                )
            )
            + "\nPer-field mismatch (top 8):\n\n"
            + _md_table(fields.head(8))
        )
    e4_path = REPORT / "E4_llm_delta.json"
    if e4_path.exists():
        e4 = json.loads(e4_path.read_text(encoding="utf-8"))
        q = e4["parser"]
        parts.append(
            "## E4 instruction -> delta\n\n"
            + _md_table(
                pd.DataFrame(
                    [
                        {"item": "parser", "value": q["parser"]},
                        {"item": "eval items", "value": q["n"]},
                        {"item": "exact match", "value": q["exact_match"]},
                        {"item": "op precision", "value": q["op_precision"]},
                        {"item": "op recall", "value": q["op_recall"]},
                        {"item": "deltas applied in replay", "value": e4["deltas_applied"]},
                    ]
                )
            )
        )

    header = f"""# rec-control-lab · measurement report

Generated from `runs/` by `python -m experiments.report`. Every table below is
recomputed from the parquet artefacts of a single experiment; `python -m metrics.recompute E1`
must return zero mismatches for these numbers to stand.

**This is a replay of historical logs plus counterfactual estimation, not an A/B test.**
The synthetic adapter is the default so that a clean clone can reproduce every
number without downloading a dataset; synthetic results say nothing about KuaiRand.
E0 also runs a real MovieLens-25M ranking calibration when the CSVs are present;
MIND-small and KuaiRand rows are marked skipped when a release is not installed.

Figures: {", ".join(p.name for p in figs) if figs else "none"}
"""
    body = "\n\n".join(parts)
    path = REPORT / "REPORT.md"
    path.write_text(header + "\n" + body, encoding="utf-8")
    return path


def main() -> int:
    path = build()
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
