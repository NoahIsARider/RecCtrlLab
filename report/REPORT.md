# rec-control-lab · measurement report

Generated from `runs/` by `python -m experiments.report`. Every table below is
recomputed from the parquet artefacts of a single experiment; `python -m metrics.recompute E1`
must return zero mismatches for these numbers to stand.

**This is a replay of historical logs plus counterfactual estimation, not an A/B test.**
The synthetic adapter is the default so that a clean clone can reproduce every
number without downloading a dataset; synthetic results say nothing about KuaiRand.
E0 also runs a real MovieLens-25M ranking calibration when the CSVs are present;
MIND-small and KuaiRand rows are marked skipped when a release is not installed.

Figures: fig1_tradeoff.png, fig2_l_effect.png, fig3_dispatch.png, fig4_sensitivity.png, fig5_ablation.png

## E1 suppression / damage frontier

| cell | blk_ttl | diff_topk | diff_theta | penalty_lambda | sweep_direct | sweep_diffuse | sweep_total | l_effect_requests | l_effect_censored | cdr_content | cdr_experience | auc | gauc | ndcg_shown@10 | ece | p99_ms | control_write_p99_ms | dispatch_p99_ms | n_events | override_blk_ttl | override_diff_topk | override_diff_theta | override_penalty_lambda |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blk_ttl_3600 | 3600 | 50 | 0.8500 | 0.1000 | 13 | 67 | 80 | 0.5 | 0.8592 | 0.5769 | 0.3889 | 0.7105 | 0.6988 | 0.7188 | 0.2848 | 6.1517 | 0.6983 | 0.0000 | 71 | 3600.0000 | n/a | n/a | n/a |
| blk_ttl_86400 | 86400 | 50 | 0.8500 | 0.1000 | 33 | 81 | 114 | 2 | 0.8169 | 0.3913 | 0.2978 | 0.7105 | 0.6988 | 0.7190 | 0.2848 | 6.2510 | 0.5572 | 0.0000 | 71 | 86400.0000 | n/a | n/a | n/a |
| diff_topk_10 | 604800 | 10 | 0.8500 | 0.1000 | 42 | 63 | 105 | 1 | 0.8592 | 0.1724 | 0.0727 | 0.7105 | 0.6988 | 0.7192 | 0.2848 | 6.2637 | 0.5376 | 0.0000 | 71 | n/a | 10.0000 | n/a | n/a |
| diff_topk_200 | 604800 | 200 | 0.8500 | 0.1000 | 42 | 97 | 139 | 2 | 0.8451 | 0.3827 | 0.2357 | 0.7105 | 0.6988 | 0.7195 | 0.2848 | 6.3395 | 0.9216 | 0.0000 | 71 | n/a | 200.0000 | n/a | n/a |
| diff_theta_0.7 | 604800 | 50 | 0.7000 | 0.1000 | 42 | 99 | 141 | 2 | 0.8169 | 0.3544 | 0.2177 | 0.7105 | 0.6988 | 0.7192 | 0.2848 | 6.5515 | 0.7847 | 0.0000 | 71 | n/a | n/a | 0.7000 | n/a |
| diff_theta_0.95 | 604800 | 50 | 0.9500 | 0.1000 | 42 | 101 | 143 | 1 | 0.7887 | 0.3117 | 0.0955 | 0.7105 | 0.6988 | 0.7190 | 0.2848 | 6.5689 | 0.6676 | 0.0000 | 71 | n/a | n/a | 0.9500 | n/a |
| penalty_lambda_0.01 | 604800 | 50 | 0.8500 | 0.0100 | 42 | 46 | 88 | 1.5 | 0.8873 | 0.0417 | 0.0437 | 0.7105 | 0.6988 | 0.7196 | 0.2848 | 6.6117 | 0.5539 | 0.0000 | 71 | n/a | n/a | n/a | 0.0100 |
| penalty_lambda_0.5 | 604800 | 50 | 0.8500 | 0.5000 | 42 | 320 | 362 | 0 | 0.7042 | 0.6329 | 0.1219 | 0.7105 | 0.6988 | 0.7170 | 0.2848 | 18.1876 | 3.8194 | 0.0000 | 71 | n/a | n/a | n/a | 0.5000 |
| reference | 604800 | 50 | 0.8500 | 0.1000 | 42 | 99 | 141 | 2 | 0.8169 | 0.3544 | 0.2177 | 0.7105 | 0.6988 | 0.7192 | 0.2848 | 6.1677 | 0.7384 | 0.0000 | 71 | n/a | n/a | n/a | n/a |
| combo_0 | 604800 | 10 | 0.9500 | 0.1000 | 42 | 62 | 104 | 1 | 0.8592 | 0.1579 | 0.0727 | 0.7105 | 0.6988 | 0.7193 | 0.2848 | 6.2831 | 0.4412 | 0.0000 | 71 | n/a | 10.0000 | 0.9500 | n/a |
| combo_1 | 604800 | 50 | 0.8500 | 0.1000 | 42 | 99 | 141 | 2 | 0.8169 | 0.3544 | 0.2177 | 0.7105 | 0.6988 | 0.7192 | 0.2848 | 6.1536 | 0.4880 | 0.0000 | 71 | n/a | 50.0000 | 0.8500 | n/a |
| combo_2 | 604800 | 200 | 0.7000 | 0.1000 | 42 | 97 | 139 | 2 | 0.8451 | 0.3827 | 0.2357 | 0.7105 | 0.6988 | 0.7195 | 0.2848 | 6.3171 | 0.9026 | 0.0000 | 71 | n/a | 200.0000 | 0.7000 | n/a |
| combo_3 | 604800 | 50 | 0.9500 | 0.5000 | 42 | 238 | 280 | 0 | 0.7324 | 0.5316 | 0.0000 | 0.7105 | 0.6988 | 0.7181 | 0.2848 | 6.3141 | 0.5702 | 0.0000 | 71 | n/a | 50.0000 | 0.9500 | 0.5000 |


## E1 seed variance (reference and combo cells)

| cell | n_seeds | sweep_total_mean | sweep_total_std | cdr_content_mean | cdr_content_std | l_effect_requests_mean | l_effect_requests_std | auc_mean | auc_std | gauc_mean | gauc_std | p99_ms_mean | p99_ms_std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | 3 | 90.0000 | 36.5787 | 0.4998 | 0.1517 | 0.6667 | 0.9428 | 0.7030 | 0.0065 | 0.6922 | 0.0065 | 6.4850 | 0.2251 |
| combo_0 | 3 | 60.3333 | 31.2019 | 0.3124 | 0.1525 | 0.3333 | 0.4714 | 0.7030 | 0.0065 | 0.6922 | 0.0065 | 6.5428 | 0.1847 |
| combo_1 | 3 | 90.0000 | 36.5787 | 0.4998 | 0.1517 | 0.6667 | 0.9428 | 0.7030 | 0.0065 | 0.6922 | 0.0065 | 6.2784 | 0.1912 |
| combo_2 | 3 | 101.0000 | 26.9196 | 0.5249 | 0.1182 | 1.0000 | 0.8165 | 0.7030 | 0.0065 | 0.6922 | 0.0065 | 6.4987 | 0.1815 |
| combo_3 | 3 | 213.3333 | 47.3943 | 0.6396 | 0.0814 | 0.0000 | 0.0000 | 0.7030 | 0.0065 | 0.6922 | 0.0065 | 6.8042 | 0.3563 |

The parameter grid remains a single-seed screen; only the reference and combo cells are repeated.

## E1 theta geometry audit (harder embeddings)

| cell | blk_ttl | diff_topk | diff_theta | penalty_lambda | sweep_direct | sweep_diffuse | sweep_total | l_effect_requests | l_effect_censored | cdr_content | cdr_experience | auc | gauc | ndcg_shown@10 | ece | p99_ms | control_write_p99_ms | dispatch_p99_ms | n_events | override_diff_theta | adapter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hard_theta_0.7 | 604800 | 50 | 0.7000 | 0.1000 | 9 | 27 | 36 | 1.5 | 0.9444 | 0.6071 | 0.1607 | 0.7137 | 0.6997 | 0.7122 | 0.2872 | 6.7748 | 0.8980 | 0.0000 | 72 | 0.7000 | synthetic_hard |
| hard_theta_0.85 | 604800 | 50 | 0.8500 | 0.1000 | 9 | 28 | 37 | 1 | 0.9306 | 0.6429 | 0.1606 | 0.7137 | 0.6997 | 0.7122 | 0.2872 | 6.5605 | 0.7497 | 0.0000 | 72 | 0.8500 | synthetic_hard |
| hard_theta_0.95 | 604800 | 50 | 0.9500 | 0.1000 | 9 | 13 | 22 | 1 | 0.9028 | 0.3750 | 0.1991 | 0.7137 | 0.6997 | 0.7115 | 0.2872 | 6.5447 | 0.5568 | 0.0000 | 72 | 0.9500 | synthetic_hard |

On the default synthetic embeddings the theta sweep is non-binding at TopK=50. These cells use `synthetic_hard` (closer category centroids) so the threshold changes the diffusion set.

## E0 baseline diagnostics

| item | value |
|---|---|
| recall@200 (full catalogue) | 0.6622 |
| dispatch p99, event-driven (ms) | 0.0000 |
| dispatch p99, buffered (ms) | 231485.8800 |
| recommend p99 (ms) | 6.2449 |
| replay span (days) | 2.2374 |


## E0 ranking baseline calibration

| cell | auc | gauc | ndcg_shown@10 | p99_ms | note |
|---|---|---|---|---|---|
| calib_movielens | 0.9778 | 0.9726 | 0.8379 | 16.0794 | n/a |
| calib_movielens_rule | 0.9778 | 0.9726 | 0.8379 | 14.1423 | n/a |
| calib_mind_small | n/a | n/a | n/a | n/a | skipped: FileNotFoundError: data\MINDsmall_train\behaviors.tsv missing; run `python scripts/download_data.py mind_small` |
| calib_qilin | n/a | n/a | n/a | n/a | skipped: FileNotFoundError: no interaction table under data\qilin; run scripts/download_data.py qilin |

movielens: control-on minus control-off GAUC = +0.000000


## E1 W / delta sensitivity

| W | delta | median_lag | median_lag_ms | censoring_rate | measured | n_events |
|---|---|---|---|---|---|---|
| 2.0000 | 0.3000 | 2.0000 | 388199.0000 | 0.7606 | 17.0000 | 71 |
| 2.0000 | 0.5000 | 1.5000 | 387845.5000 | 0.7746 | 16.0000 | 71 |
| 2.0000 | 0.7000 | 2.0000 | 387492.0000 | 0.7887 | 15.0000 | 71 |
| 3.0000 | 0.3000 | 1.0000 | 373196.0000 | 0.7887 | 15.0000 | 71 |
| 3.0000 | 0.5000 | 2.0000 | 373196.0000 | 0.8169 | 13.0000 | 71 |
| 3.0000 | 0.7000 | 3.0000 | 749645.0000 | 0.8592 | 10.0000 | 71 |
| 5.0000 | 0.3000 | 0.0000 | 388199.0000 | 0.8451 | 11.0000 | 71 |
| 5.0000 | 0.5000 | 2.0000 | 388199.0000 | 0.8732 | 9.0000 | 71 |
| 5.0000 | 0.7000 | 2.5000 | 372553.5000 | 0.9155 | 6.0000 | 71 |


## E2 four-mechanism ablation

| row | rule_block | realtime_feat | periodic_retrain | llm_delta | gauc | auc | ndcg_shown@10 | sweep_total | l_effect_requests | l_effect_censored | cdr_content | cdr_experience | p99_ms | dispatch_p99_ms | n_retrains | d_gauc | d_l_effect | d_cdr | d_p99 | interaction_gauc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0 | 0 | 0 | 0.6993 | 0.7096 | 0.7256 | 0 | n/a | 1.0000 | 0.0000 | 0.0000 | 6.1924 | 0.0000 | 0 | 0.0000 | n/a | 0.0000 | 0.0000 | n/a |
| plus_rule | 1 | 0 | 0 | 0 | 0.6993 | 0.7096 | 0.7255 | 137 | 2 | 0.8310 | 0.3467 | 0.0849 | 6.2577 | 0.0000 | 0 | 0.0000 | n/a | 0.3467 | 0.0653 | n/a |
| plus_realtime | 0 | 1 | 0 | 0 | 0.6988 | 0.7105 | 0.7194 | 0 | n/a | 1.0000 | 0.0000 | 0.0000 | 6.1366 | 0.0000 | 0 | -0.0005 | n/a | 0.0000 | -0.0558 | n/a |
| plus_retrain | 0 | 0 | 1 | 0 | 0.9016 | 0.9012 | 0.8333 | 0 | n/a | 1.0000 | 0.0000 | 0.0000 | 5.8452 | 0.0000 | 6 | 0.2024 | n/a | 0.0000 | -0.3472 | n/a |
| plus_llm_delta | 0 | 0 | 0 | 1 | 0.6993 | 0.7096 | 0.7241 | 266 | 1 | 0.8873 | 0.6364 | 0.0629 | 7.6033 | 0.0000 | 0 | 0.0000 | n/a | 0.6364 | 1.4109 | n/a |
| rule_plus_retrain | 1 | 0 | 1 | 0 | 0.9016 | 0.9012 | 0.8333 | 87 | 1.5 | 0.8873 | 0.0800 | 0.0000 | 6.1502 | 0.0000 | 6 | 0.2024 | n/a | 0.0800 | -0.0422 | 0.0000 |
| all_on | 1 | 1 | 1 | 1 | 0.9027 | 0.9021 | 0.8343 | 143 | 0.5 | 0.7465 | 0.3226 | 0.0054 | 6.5496 | 0.0000 | 6 | 0.2035 | n/a | 0.3226 | 0.3572 | n/a |


## E5 retrain audit: forward holdout and shuffled labels

| row | label_mode | retrain_fraction | n_retrains | n_train_replay_requests | n_holdout_requests | shuffled_batches | full_auc | full_gauc | holdout_auc | holdout_gauc | holdout_ndcg@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base_forward | real | 0.7500 | 0 | 1500 | 500 | 0 | 0.7096 | 0.6993 | 0.7082 | 0.7008 | 0.7335 |
| retrain_forward | real | 0.7500 | 6 | 1500 | 500 | 0 | 0.9012 | 0.9016 | 0.9171 | 0.9173 | 0.8391 |
| retrain_forward_shuffled | shuffled | 0.7500 | 6 | 1500 | 500 | 1500 | 0.5885 | 0.5937 | 0.6487 | 0.6463 | 0.7084 |
| retrain_full_in_sample | real | 1.0000 | 6 | 2000 | 0 | 0 | 0.9012 | 0.9016 | 0.9012 | 0.9016 | 0.8333 |

forward-holdout GAUC gain: 0.21644583156695996
shuffled-label GAUC gain: -0.05453967428694473
in-sample GAUC gain: 0.20083424774352443
verdict: retraining gain survives a strict forward holdout and depends on real labels; the synthetic generator is stationary, so this is not an online-learning claim

## E3 training-serving consistency

| check | value |
|---|---|
| field mismatch rate (snapshot vs pit rebuild) | 0.0000 |
| checker sensitivity (5% injected) | 0.0454 |
| score drift p99 | 0.0000 |
| AUC pit join | 0.7229 |
| AUC latest join | 0.7617 |
| AUC inflation from leaking join | 0.0388 |
| ASOF future rows | 0.0000 |

Per-field mismatch (top 8):

| field | n | mismatch | mismatch_rate | max_abs_diff |
|---|---|---|---|---|
| u_events | 7185 | 0 | 0.0000 | 0.0000 |
| u_clicks | 7185 | 0 | 0.0000 | 0.0000 |
| u_ctr | 7185 | 0 | 0.0000 | 0.0000 |
| u_cat_events | 7185 | 0 | 0.0000 | 0.0000 |
| u_cat_ctr | 7185 | 0 | 0.0000 | 0.0000 |
| rt_cat_cnt_5m | 7185 | 0 | 0.0000 | 0.0000 |
| rt_cnt_5m | 7185 | 0 | 0.0000 | 0.0000 |
| rt_seen_item | 7185 | 0 | 0.0000 | 0.0000 |


## E4 instruction -> delta

| item | value |
|---|---|
| parser | rule |
| eval items | 41 |
| exact match | 0.9024 |
| op precision | 1.0000 |
| op recall | 0.9167 |
| deltas applied in replay | 47 |
