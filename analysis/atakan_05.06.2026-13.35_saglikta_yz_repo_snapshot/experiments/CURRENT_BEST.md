# Current Best Models

Last updated: 2026-05-18 16:50 Europe/Istanbul
Owner: Codex

This file summarizes the best local validation candidates after the integrated tactical night run. These are local validation/proxy results, not official hidden-test scores.

## 1. Main robust candidate

Model: `integrated_correlation_pruned_probability_ensemble`

- Type: 40-member CatBoost probability ensemble
- Proxy: `0.8600`
- Official-like F1/MCC: `0.6640 / 0.5493`
- Official-like precision: `0.6259`
- KANSER F1: `0.8108`
- PAH F1: `0.8258`
- CFTR F1: `0.8485`
- Recommended use: main hidden-test candidate when robustness is preferred.

Artifacts:

- Manifest: `experiments/integrated_correlation_pruned_probability_ensemble/2026-05-18_1650__Codex/manifests/best_integrated_ensemble.json`
- Decision table: `experiments/integrated_correlation_pruned_probability_ensemble/2026-05-18_1650__Codex/metrics/final_decision_table.csv`
- Full archive mirror: `experiments/codex_full_archive/2026-05-18_1650__Codex/outputs/integrated_tactical_night_run/night_run/`

## 2. Best proxy/single challenger

Model: `hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20`

- Type: CatBoost single model
- Proxy: `0.8697`
- Official-like F1/MCC: `0.6040 / 0.5366`
- Official-like precision: `0.5126`
- KANSER F1: `0.8182`
- PAH F1: `0.8129`
- CFTR F1: `0.9091`
- Recommended use: challenger when proxy/leaderboard-like score is prioritized.

Artifacts:

- Model: `experiments/hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20/2026-05-18_1650__Codex/models/ensemble_model_0_hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20_seed7.cbm`
- Schema: `experiments/hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20/2026-05-18_1650__Codex/schemas/ensemble_model_0_hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20_seed7.json`

## 3. Best robust single model

Model: `hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_precision_guarded`

- Type: CatBoost single model
- Proxy: `0.8655`
- Official-like F1/MCC: `0.6250 / 0.5600`
- Official-like precision: `0.5505`
- KANSER F1: `0.8036`
- PAH F1: `0.8312`
- CFTR F1: `0.8750`
- Recommended use: single-model fallback if ensemble is not desired.

Artifacts:

- Model: `experiments/hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_precision_guarded/2026-05-18_1650__Codex/models/best_integrated_single.cbm`
- Schema: `experiments/hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_precision_guarded/2026-05-18_1650__Codex/schemas/best_integrated_single.json`

## Validation notes

- Hidden test data was not available locally.
- Scores are based on group-safe train/validation splits, official-like benign-heavy MASTER validation, and panel no-overlap validation.
- Leakage check was clean: `Variant_ID` and `Label` were not used as model features.
