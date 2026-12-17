# Handoff

For the next agent or engineer picking this repo up. Read this before changing
anything, then read `DESIGN.md` (specification) and `report/REPORT.md`
(generated results). This file is state, not documentation of intent.

Last updated: 2026-12-17, after E5 retrain audit, multi-seed E1, theta geometry,
real MovieLens-25M calibration, Web diff/detail controls, and a full
`python -m experiments.reproduce` pass (1075 s in this environment).

## 1. What this repo is

A bench that measures a recommendation control plane instead of describing it.
It replays historical logs, applies four feedback mechanisms (rule blacklist +
similarity diffusion, realtime features, periodic incremental retraining, LLM
preference deltas), and reports effect latency, suppression volume, collateral
damage, consistency and leakage with fixed definitions.

Spec: `DESIGN.md` (appendices D and E hold the front-end style contract and the
documented deviations from the spec).

## 2. Status

| item | state | evidence |
|---|---|---|
| M0 schema + adapters | done | `adapters/`, 4 real adapters + synthetic |
| M1 control plane | done | `control/`, version counter, TTL, delta chain with conflict detection |
| M2 features | done | `features/compute.py` is the only implementation |
| M3 recall/rank/rerank | done | `serving/`, LightGBM on CPU |
| M4 replay + bus | done | `replay/simulator.py`, `bus/consumer.py` dual-trigger dispatch |
| M5 metrics | done | `metrics/`, recompute from parquet |
| M6 consistency + leakage | done | `verify/`, E3 |
| M7 experiments E0-E5 | done | `experiments/`, `report/REPORT.md`; E5 is the retrain audit |
| M8 web | done | `web/`, replay diff + run detail verified in a browser |
| tests | 45 passing | `python -m pytest -q` |
| full reproduce | 1075 s on this laptop | `python -m experiments.reproduce` |
| recompute | 0 mismatches on all 43 cells | `python -m metrics.recompute E0 E1 E2 E3 E4 E5` |

Working tree is clean-ish but **uncommitted**: no git repository has been
initialised in this folder. Do not `git init` and dump 200 MB of `data/` into it;
`.gitignore` already excludes `data/**`, `runs/`, `report/`, `artifacts/`.

## 3. Current numbers (synthetic adapter, seed 42, 2000 replayed requests)

Copy these only with their provenance: `report/E*_summary.csv`,
`report/E1_repeats.csv`, `report/E1_theta_geometry.csv`,
`report/E5_retrain_audit.json`, `report/E3_consistency.json`,
`report/E4_llm_delta.json`.

- E0 base: AUC 0.7105, GAUC 0.6988, NDCG_shown@10 0.7194, recall@200 0.662,
  recommend p99 6.2 ms, replay span 2.24 days. Real MovieLens-25M calibration:
  AUC 0.9778, GAUC 0.9726, rule-on minus rule-off GAUC 0.000000; MIND/Qilin
  rows are `skipped` because the releases are not installed.
- E1 frontier: `penalty_lambda` 0.01 → sweep 88 / CDR 0.042; 0.5 → sweep 362 /
  CDR 0.633. `diff_topk` 10 → sweep 105 / CDR 0.172; 200 → 139 / 0.383.
  `blk_ttl` 1 h → 80, 7 d → 141. `diff_theta` 0.70 and 0.95 give 141 / 143 on
  default synthetic: theta does not bind at TopK=50.
- E1 seeds (reference/combos only, 3 seeds): reference sweep 90 ± 36.6,
  CDR 0.500 ± 0.152; combo_3 sweep 213 ± 47.4, CDR 0.640 ± 0.081. The grid
  itself remains single-seed.
- E1 theta geometry (`synthetic_hard`): θ=0.70 → sweep 36, θ=0.85 → 37,
  θ=0.95 → 22. CDR 0.607 / 0.643 / 0.375. This is an audit, not the headline.
- E1 L_effect: median 0.5–2 requests, censoring ≈ 0.80. Censoring is reported,
  not imputed.
- E2: base GAUC 0.6993; +rule 0.6993 / sweep 137; +realtime 0.6988;
  **+retrain 0.9016**; +llm_delta 0.6993 / sweep 266; all_on 0.9027. The
  seven-row ablation table is unchanged by the audit experiments.
- E3: field mismatch 0.000000 (control fields excluded by design), checker
  sensitivity 4.54% on a 5% injected fault, score drift 0.0, pit-vs-latest AUC
  0.7229 vs 0.7617 (**+0.039 inflation**), ASOF future rows 0, time-shift probe
  +1 h → 0.7692.
- E4: rule parser 0.902 exact match / 1.00 op precision / 0.917 op recall on 41
  hand-labelled instructions, 47 deltas applied in replay.
- E5 retrain audit: forward holdout GAUC 0.9173 vs base 0.7008 (**+0.2164**),
  shuffled-label control 0.6463 (**-0.0545**), in-sample 0.9016. The E2 jump
  survives a strict forward holdout and depends on real labels, but remains a
  stationary-synthetic finding.

## 4. Invariants — breaking these invalidates the report

1. `features/compute.py` is the only feature implementation. Online, offline and
   replay all call `FeatureState.vector`. Do not add a "quick offline copy".
2. Control-plane features (`ctl_*`) are logged but excluded from
   `MODEL_FEATURES`. Including them leaks the intervention into the score.
3. Suppression is always `cf_shown - shown`. `cf_shown` is the counterfactual
   ranking with the control layer off. Never redefine it as a top-k cutoff.
4. Splits are time-ordered (`time_split`). No random splits anywhere.
5. Rule parser: dataset-native category tokens win over the curated lexicon
   (`RuleParser(vocabulary=...)`). Both replay and the web app pass one.
6. Time alignment: the replay stamps a page's events at the page timestamp, so
   the offline rebuild (`event_ts < request_ts`) sees the same state. Changing
   one side alone reintroduces `rt_since_last_s` drift of 88%.
7. Audit knobs are audit-only: `retrain_label_mode=real` and
   `retrain_holdout_fraction=1.0` are the defaults. E5 may permute labels and
   freeze the model before a forward holdout; never enable either in E0-E4, and
   never let shuffled labels reach `snapshot.parquet`.

## 5. Environment gotchas (all already worked around — do not undo)

- **Non-ASCII path.** The repo lives under a Chinese path on Windows. LightGBM's
  C API cannot write model files there; `serving/ranker.py` saves and loads via
  `model_to_string()` / `Booster(model_str=...)`. Keep it.
- **Anaconda pandas was corrupted** on this machine (files renamed to `~ore`).
  Fixed with `pip install --force-reinstall --no-deps pandas`. numpy,
  lightgbm, pyarrow, duckdb were installed into the same interpreter.
- **Loopback across shell calls.** A sandboxed shell call cannot reach a server
  started by a previous call. Either start and query inside one call, or start
  the server with `run_in_background` and let the browser agent hit it.
- **Browser agent** needs the server already listening; it reports
  `ERR_CONNECTION_REFUSED` if it races the startup import (~20 s, first request
  also builds/loads the model).
- `python -m experiments.reproduce` prints via a pipe, so the log may look empty
  while it runs. Watch `runs/` instead. With E0 calibration, E1 repeats and E1
  geometry it now takes ~18 min, not ~4 min.
- **MovieLens-25M is installed locally** at `data/ml-25m/` (250 MB archive plus
  `ratings.csv` / `movies.csv`). `curl --output` with an absolute Chinese path
  silently mangles it; use a relative `data/ml-25m.zip` from the repo root.
  `data/` is gitignored, so a clean clone skips calibration honestly.
- `uvicorn` is not on the shell PATH; launch the dashboard with
  `python -m uvicorn web.app:app --port 8001`. Port 8000 may still hold a stale
  server from an earlier session — check the API response shape before trusting
  a browser screenshot.

## 6. Open items and what was closed this round

Closed:

1. **E2 retrain jump audited (E5).** Forward holdout (last 25% of replay never
   used for retraining) keeps GAUC 0.9173 vs base 0.7008; shuffling only the
   retraining labels collapses it to 0.6463. The gain is label-dependent and
   survives a strict future window. It is still a stationary-synthetic result,
   not online learning or an A/B conclusion.
2. **E1 seeds added.** `repeats: 3` now drives reference + four combo cells;
   raw rows are in `report/E1_repeats_raw.csv`, mean/std in
   `report/E1_repeats.csv`. Variance is large enough that the single-seed grid
   must be described as a screen.
3. **`diff_theta` non-binding addressed.** `synthetic_hard` shrinks category
   centroids so θ=0.95 cuts diffuse suppression from 37 to 22. Default
   synthetic is unchanged; the headline limitation stays explicit.
4. **Web gaps closed.** Recommend rows have a `diff` button wired to
   `/api/replay` (now returns the requested item and its presence with/without
   control), and the run table has a `metrics` button wired to
   `/api/run/{exp}/{cell}`. Verified in a browser, no console errors.
5. **Ranking baseline calibration closed for MovieLens.** E0 runs control-off
   and rule-on cells on real `ml-25m`; both give GAUC 0.9726 (Δ 0.000000), so
   the control layer does not degrade the ranker on real data.

Still open:

1. **KuaiRand-1K release not installed.** Zenodo was unreachable from this
   environment. The adapter now *requires* `is_hate` (fails loudly), parses
   `is_dislike` aliases and item tags, and is covered by schema-level CSV
   fixtures in `tests/test_adapters.py`; no KuaiRand numbers are claimed.
2. **MIND-small unavailable** at the public blob URL (409). E0 records
   `skipped` rather than inventing a calibration row.
3. **Full-grid seeds** would be the next report-grade step if significance,
   not screening, is required; only reference/combo are 3-seed today.

## 7. Do not

- Do not remove the "attributable suppression" condition in `metrics/control.py:l_effect`.
  Without it a feed that merely moved on scores as an instant effect.
- Do not re-add control features to the model to make E2 look better.
- Do not quote synthetic numbers as KuaiRand numbers, and do not remove the
  three honesty statements from the report.
- Do not replace the replay with a closed-loop simulator that invents user
  behaviour: labels come from the log, distractors count as zeros.
- Do not write a second feature implementation, a second split, or a second
  rerank pipeline for an experiment.

## 8. Where things live

```
DESIGN.md              specification + appendices D (front-end style) / E (deviations)
README.md              public entry point, screenshots, honesty boundaries
HANDOFF.md             this file
config/params.yaml     parameter registry (every run copies it into runs/)
config/profiles.yaml   mechanism switches + degradation matrix
adapters/              dataset -> Event/Interaction; synthetic default, synthetic_hard for θ audit
control/               params, store (local|redis), diffusion, delta chain, state
features/              compute (single impl), pit_join (samples + ASOF audit), snapshots
serving/               recall, ranker, rerank (with counterfactual), service
replay/simulator.py    the loop that drives everything
bus/                   inproc | redis streams | redpanda, dual-trigger consumer
metrics/               offline, online, control metrics, engine, recompute
verify/                consistency checks, leakage probe, CLIs
experiments/           E0..E5 yaml, run.py, report.py, reproduce.py (E5 = retrain audit)
llm/                   parser (rule + Qwen), schema, eval_set.jsonl, server
web/                   FastAPI app, live state, static dashboard
tests/                 45 tests; test_features.tiny_dataset is the shared fixture
```

Regenerate everything: `python -m experiments.reproduce` (with MovieLens
installed; otherwise calibration rows are skipped), then
`python -m metrics.recompute E0 E1 E2 E3 E4 E5` (must print 0 mismatches).
