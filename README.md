# rec-control-lab

A measurable control plane for a minimal recommender pipeline.

The point of this repo is not a better recommender. It is a bench that answers
three questions with numbers instead of adjectives:

1. after a user hits "not interested", how many requests until the feed actually
   changes, how many slots were taken away, and how much of that was collateral.
2. what each mechanism contributes (rule layer, realtime features, periodic
   retraining, LLM preference deltas) when all four run on the same data, the
   same time split, the same ranker and the same metric definitions.
3. whether the features the model trains on are the same ones it sees at serving
   time, and how much a naive join inflates the offline metric.

`DESIGN.md` is the specification. `report/REPORT.md` is generated from
`runs/` and is the only place results should be quoted from. The committed
`report/` folder is a snapshot of the last full reproduce run, and `runs/` itself
is not committed. `HANDOFF.md` is the state note for whoever picks the repo up
next.

## Screenshots

The dashboard, after one dislike on a synthetic user. Control state moved from
`blk 0 / demote 0 / v0` to `blk 1 / demote 50 / v1`, and the disliked item is
gone from the next page.

![dashboard](docs/dashboard.jpg)

The two figures the whole bench exists to produce. Left: suppression volume
against collateral damage across the parameter grid. Right: what each mechanism
contributes when all four run on identical data and an identical ranker.

![frontier](docs/fig1_tradeoff.png)

![ablation](docs/fig5_ablation.png)

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q                     # 45 tests
python -m experiments.reproduce         # E0..E5 + report, 1075 s measured on a laptop
uvicorn web.app:app --port 8000         # http://localhost:8000
```

Docker, three profiles:

```bash
docker compose up                       # core: api + redis
docker compose --profile streaming up   # + redpanda
docker compose --profile llm up         # + local Qwen parser
```

No GPU is required. No dataset is required either: the default adapter is
`synthetic`, which reproduces the structure of KuaiRand-1K (per-request candidate
pools, random-exposure slots, sparse explicit dislike, long-tailed item
popularity) so that a clean clone can reproduce every number offline.

## Commands

| command | what it does |
|---|---|
| `python -m experiments.reproduce` | runs E0..E5, then builds `report/` |
| `python -m experiments.report` | rebuilds figures and `report/REPORT.md` from existing `runs/` |
| `python -m experiments.run E5` | retrain audit: forward holdout + shuffled labels |
| `python -m experiments.run E1` | single experiment; includes seed repeats and theta geometry audit |
| `python -m metrics.recompute E1` | recomputes metrics from parquet, diffs against `metrics.json` |
| `python -m verify.consistency_check` | consistency tables, leakage probe |
| `make verify` | same, through make |
| `python scripts/download_data.py kuairand_1k` | tells you where to get the real data and what to extract |

## What comes out

| artefact | source |
|---|---|
| `report/fig1_tradeoff.png` | suppression volume vs collateral damage across the parameter grid |
| `report/fig2_l_effect.png` | effect latency vs theta / TopK |
| `report/fig3_dispatch.png` | dispatch p99, event-driven vs buffered |
| `report/fig4_sensitivity.png` | W / delta sensitivity of the latency verdict |
| `report/fig5_ablation.png` | four-mechanism ablation, ΔGAUC and sweep |
| `report/E1_repeats.csv` | three-seed mean/std for reference and combo cells |
| `report/E1_theta_geometry.csv` | theta sweep on embeddings where the threshold binds |
| `report/E5_retrain_audit.csv` | forward-holdout and shuffled-label retrain controls |
| `report/REPORT.md` | every table above, generated from `runs/` |
| `runs/<exp>/<cell>/` | `params.json`, `metrics.json`, `slots/requests/feedback/snapshot.parquet` |

## How the measurement works

**Replay, not simulation from scratch.** Each replayed request starts from the
logged page plus a deterministic set of popularity-sampled distractors, and the
system has to choose which slots to fill. Labels come only from the log.
Unlabelled distractors count as zeros, which biases NDCG against the system, not
for it. Everything downstream (control state, snapshot, retraining) uses the
system's own output, so feedback timing is real.

**Counterfactual inside every request.** The reranker runs twice: once with the
control layer and once without. `cf_shown - shown` is by construction the set of
slots the control plane took away, which is what `Sweep(T)` counts and what makes
the number attributable instead of confounded with the ordinary top-k cutoff.

**Three primary metrics.**

- `L_effect`: for a feedback event at `t0`, the first request index after `t0`
  such that, over `W` consecutive requests, the exposure rate of the target set
  `{i} ∪ S(i)` has fallen to `(1 - delta)` of its prior baseline **and** at least
  one target slot was suppressed by the control plane in that window. Both
  conditions are required: a feed that simply moved on is not an effect.
  Right-censoring is reported, never imputed.
- `Sweep(T)`: suppressed exposure slots within `T` requests, split into direct
  (the seed item) and diffuse (its neighbours).
- `CDR_content` / `CDR_experience`: proxy damage. The first is the share of
  suppressed slots whose item the user never gave negative feedback on. The
  second is the relative loss of positive feedback, estimated from random-exposure
  slots.

`AUC` and `GAUC` are always reported together, GAUC only over users with both
classes and weighted by exposure count. Latency is reported as p99 per stage,
never as a mean.

## Architecture

```
adapters/   dataset -> one Event/Interaction schema  (kuairand_1k, qilin, movielens, mind_small, synthetic, synthetic_hard)
bus/        inproc | redis streams | redpanda, idempotency, watermark, dual-trigger dispatch
control/    params, blacklist+diffusion store, delta chain, mechanism switches, version counter
features/   compute.py is the ONLY feature implementation; pit_join.py builds samples; snapshots.py
serving/    recall -> LightGBM rank -> rerank pipeline (filter, diversity, penalties, validation)
replay/     closed-loop log replay that drives everything above
metrics/    offline, engineering, control metrics; recompute.py re-derives them from parquet
verify/     snapshot diff, score drift, pit-vs-latest, ASOF audit, time-shift probe
experiments/E0..E5 yaml + runner + report builder (E5 = retrain audit)
llm/        single-turn instruction -> structured delta (rule parser first, Qwen optional)
web/        FastAPI + a static instrument panel
```

Two invariants are enforced by tests rather than by convention:

- `features/compute.py` is the only feature implementation. The offline path and
  the online path call the same `FeatureState.vector`.
- control-plane features are logged but excluded from `MODEL_FEATURES`. Otherwise
  the intervention leaks into the score and E2 becomes uninterpretable.

## Results at a glance

Synthetic adapter, seed 42, 2000 replayed requests, one shared ranker per
experiment. Source of truth: `report/E*_summary.csv`, `report/E1_repeats.csv`,
`report/E1_theta_geometry.csv`, `report/E5_retrain_audit.json`,
`report/E3_consistency.json`, `report/E4_llm_delta.json`.

| experiment | headline |
|---|---|
| E0 baseline | AUC 0.711, GAUC 0.699, NDCG_shown@10 0.719, recall@200 0.662, recommend p99 6.2 ms |
| E0 MovieLens calibration | real `ml-25m`: AUC 0.978, GAUC 0.973; rule-on minus rule-off GAUC 0.000000 |
| E1 frontier | `lambda` 0.01 → sweep 88 / CDR 0.042; `lambda` 0.5 → sweep 362 / CDR 0.633. `TopK` 10 → 105 / 0.172; `TopK` 200 → 139 / 0.383 |
| E1 seeds | reference over 3 seeds: sweep 90 ± 37, CDR 0.500 ± 0.152 (seed 42 alone: 141 / 0.354) |
| E1 theta geometry | `synthetic_hard`: θ=0.70 → sweep 36, θ=0.85 → 37, θ=0.95 → 22; default embeddings remain non-binding |
| E1 latency | L_effect median 0.5–2 requests, censoring 0.80 (reported, not imputed) |
| E2 ablation | base GAUC 0.699 → +retrain 0.902, +rule sweep 137, +LLM delta sweep 266 |
| E3 consistency | field mismatch 0.000000, score drift 0.0, checker detects 4.54% of a 5% injected fault |
| E3 leakage | latest-value join inflates AUC by +0.039 over a point-in-time join |
| E4 parser | 0.902 exact match, 1.00 op precision, 0.917 op recall on 41 instructions |
| E5 retrain audit | strict forward holdout GAUC 0.917 vs base 0.701; shuffled-label control 0.646 |

Two findings need their caveats attached. On the default embeddings theta is
non-binding, so the hard-geometry sweep is an audit, not a headline. The retrain
gain depends on real labels and survives a strict forward holdout. It is measured
on a stationary synthetic generator, so E5 is a control, not an online A/B result.

## Honesty boundaries

Three statements are mandatory in the report and are repeated here:

1. every result is a **replay of historical logs plus counterfactual estimation**,
   not an online A/B test.
2. `CDR` is a **proxy metric** (similarity and behaviour proxy, newborn confidence
   interval, random-exposure counterfactual), not a complaint rate.
3. "minute-level effect" means **rule/KV updates**, not online parameter updates.
   `periodic_retrain` is incremental periodic retraining and is labelled as such.

Deviations from the spec that matter (full list in `DESIGN.md` appendix E):

- the spec's literal `CDR_content` formula filters on similarity below theta,
  which is empty by construction because diffusion already filters at theta. The
  implemented definition is "suppressed, and the user never expressed negative
  feedback on it", plus the similarity distribution so any threshold can be
  recomputed.
- replay fixes the candidate pool to the logged pool plus distractors, so recall
  quality is measured separately in E0 instead of contaminating E1/E2.
- latency is measured in-process per stage and excludes network and serialisation.
- the LLM path defaults to a rule parser. The Qwen variant needs the `llm` profile.

Also: the rule parser scores 0.90 exact match on `llm/eval_set.jsonl`, but that
eval set was written alongside the lexicon, so treat it as a regression guard
rather than a generalisation measure.

## Data

`synthetic` is the default and needs no download. Real data:

| adapter | needs | role |
|---|---|---|
| `kuairand_1k` | KuaiRand-1K CSVs | main: random exposure + explicit dislike |
| `qilin` | Qilin interaction table | Chinese category vocabulary for the instruction layer |
| `movielens` | `ml-25m/ratings.csv` | ranking baseline calibration |
| `mind_small` | `MINDsmall_train/*.tsv` | impression log with no explicit dislike |

`python scripts/download_data.py <name>` prints the landing page and the expected
layout. The KuaiRand adapter resolves columns by candidate name and raises if a
signal is missing, because a silently absent `is_hate` would turn E1 into a no-op.

## Limits worth stating before someone else does

- no real traffic, so no statement about user satisfaction is possible.
- explicit dislike is sparse, which is why the ablation reports censoring rates
  and confidence intervals instead of clean means.
- the synthetic adapter's embeddings are generated, so diffusion quality says
  nothing about KuaiRand's embedding geometry. The hard-geometry cell only shows
  the metric responds when theta has something to separate.
- the KuaiRand adapter is checked with schema-level CSV fixtures (`is_hate`,
  tag parsing, timestamp units), but no KuaiRand release was installed here, so
  no KuaiRand numbers are claimed. MovieLens-25M is the real data actually run.
- the E1 grid remains one seed per cell. Only the reference and combo cells are
  repeated across three seeds, so the grid is a screen, not a significance test.

## License

MIT, see `LICENSE`. The datasets are not redistributed here. `scripts/download_data.py`
names the source and the expected layout for each one.
