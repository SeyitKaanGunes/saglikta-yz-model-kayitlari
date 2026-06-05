# Current Best Models

Last updated: 2026-06-04 22:59 Europe/Istanbul
Owner: Tunahan

This file summarizes the best local validation candidates after the panel-router export and the official-prior F1-MCC search. These are local validation/proxy results, not official hidden-test scores.

## 1. Main deployable candidate

Model: `deployable_panel_router_hidden_stress_best`

- Type: Panel router with one CatBoost member per routed panel
- Macro F1: `0.8275`
- Macro MCC: `0.7300`
- Macro Precision: `0.8079`
- Macro Recall: `0.8540`
- Macro Specificity: `0.8854`
- Row-weighted F1/MCC: `0.7228 / 0.6409`
- All guardrails pass: `True`

Panel members:

- MASTER: `hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10`, threshold `0.775`, F1/MCC `0.6484 / 0.5871`
- KANSER: `mcc_pah_recall_safe_friend_d5`, threshold `0.84`, F1/MCC `0.8632 / 0.7972`
- PAH: `hidden_random_31_panel_feature_plus_te_official_hardened_all_labeled_d4`, threshold `0.875`, F1/MCC `0.8611 / 0.6474`
- CFTR: `hidden_anchor_scoremax_balanced_d5_precision_guarded`, threshold `0.68`, F1/MCC `0.9375 / 0.8885`

Artifacts:

- Run folder: `06_Ensemble/Tunahan__2026-06-04_1338__f1_mcc_prior_search/`
- Final manifest: `06_Ensemble/Tunahan__2026-06-04_1338__f1_mcc_prior_search/manifests/final_f1_mcc_router_manifest.json`
- Deployable table: `06_Ensemble/Tunahan__2026-06-04_1338__f1_mcc_prior_search/metrics/deployable_panel_router_best_table.csv`
- Models: `06_Ensemble/Tunahan__2026-06-04_1338__f1_mcc_prior_search/models/`
- Schemas: `06_Ensemble/Tunahan__2026-06-04_1338__f1_mcc_prior_search/schemas/`

## 1A. New guarded-router challenger

Model: `master_extratrees_signature_guard_router`

- Type: same deployable panel-router, plus a second-stage MASTER ExtraTrees guard
- Guard action: only flips selected MASTER positive predictions to benign
- Macro F1: `0.8360` vs current router `0.8275`
- Macro MCC: `0.7404` vs current router `0.7300`
- Macro Precision: `0.8256` vs current router `0.8079`
- Macro Recall: `0.8510` vs current router `0.8540`
- MASTER F1/MCC: `0.6824 / 0.6284` vs `0.6484 / 0.5871`
- MASTER Precision/Recall: `0.6667 / 0.6988` vs `0.5960 / 0.7108`
- MASTER FP/FN: `40/24 -> 29/25`

Decision: strongest new local challenger. It should not replace the deployable router until multi-seed guard validation and prediction integration are completed, but it is the clearest current path for raising MASTER MCC without destroying recall.

Artifacts:

- Run folder: `06_Ensemble/Tunahan__2026-06-04_1541__router_signature_guard_probe/`
- Before/after table: `06_Ensemble/Tunahan__2026-06-04_1541__router_signature_guard_probe/metrics/guarded_router_before_after.csv`
- Guard metrics: `06_Ensemble/Tunahan__2026-06-04_1541__router_signature_guard_probe/metrics/guard_metrics.csv`
- Guard manifest: `06_Ensemble/Tunahan__2026-06-04_1541__router_signature_guard_probe/manifests/master_signature_guard_manifest.json`
- Guard model: `06_Ensemble/Tunahan__2026-06-04_1541__router_signature_guard_probe/models/master_extratrees_signature_guard.joblib`

Multi-seed validation:

- Run folder: `06_Ensemble/Tunahan__2026-06-04_2232__router_signature_guard_multiseed/`
- MASTER base mean F1/MCC across 8 final seeds: `0.5061 / 0.4228`
- MASTER ExtraTrees guard mean F1/MCC: `0.5240 / 0.4506`
- Mean delta F1/MCC: `+0.0179 / +0.0278`
- Precision delta: `+0.0551`
- Recall delta: `-0.0181`
- F1 win-rate: `1.00`
- MCC win-rate: `1.00`
- Both win-rate: `1.00`

Decision update: multi-seed validation confirms the ExtraTrees signature guard is not just a seed-404 accident. Next step is deployability/integration, not more blind threshold-only tuning.

Deployability update:

- `predict_teknofest.py` now supports optional `--guard-manifest`.
- MASTER guard smoke prediction passed on the local MASTER CSV.
- Smoke output: `06_Ensemble/Tunahan__2026-06-04_1541__router_signature_guard_probe/predictions/master_guarded_predict_smoke.csv`
- Shared script: `99_Shared_Code/src/predict_teknofest.py`

Final candidate package:

- Run folder: `06_Ensemble/Tunahan__2026-06-04_2243__guarded_router_final_candidate/`
- Manifest: `06_Ensemble/Tunahan__2026-06-04_2243__guarded_router_final_candidate/manifests/guarded_router_final_candidate_manifest.json`
- Four-panel smoke metrics: `06_Ensemble/Tunahan__2026-06-04_2243__guarded_router_final_candidate/metrics/guarded_router_smoke_metrics.csv`
- Smoke predictions: `06_Ensemble/Tunahan__2026-06-04_2243__guarded_router_final_candidate/predictions/`
- Decision: strongest deployable challenger; keep unguarded router as fallback until final submission choice.

PAH guard note:

- PAH OOF guard can raise MCC up to `0.6829`, but recall drops from `0.9118` to `0.7941`.
- Because recall is a core guardrail, PAH guard remains diagnostic only.

## 1B. PAH F1-MCC Blend Challenger

Model: `pah_rank_average_f1_mcc_blend_router`

- Type: same deployable panel-router, but PAH route becomes a 2-member rank-average blend
- Base PAH member: `hidden_random_31_panel_feature_plus_te_official_hardened_all_labeled_d4__seed42__screen`
- PAH blend partner: `random_10_zero_plus_missing_flags_master_only_d5__seed19__final`
- PAH blend mode/weights: `rank_average`, `0.50 / 0.50`
- PAH threshold: `0.310`
- PAH F1/MCC: `0.8667 / 0.6561` vs current PAH router `0.8611 / 0.6474`
- PAH Precision/Recall: `0.7927 / 0.9559` vs `0.8158 / 0.9118`
- Decision: accepted challenger because F1, MCC, and recall improve together. Precision drops slightly, so it should be treated as a challenger, not a blind replacement.

Combined projection with the MASTER ExtraTrees guard:

- Macro F1/MCC: `0.8374 / 0.7426`
- Current deployable router Macro F1/MCC: `0.8275 / 0.7300`
- MASTER-guard-only Macro F1/MCC: `0.8360 / 0.7404`

Artifacts:

- Run folder: `06_Ensemble/Tunahan__2026-06-04_2259__pah_f1_mcc_blend_probe/`
- Portable manifest: `06_Ensemble/Tunahan__2026-06-04_2259__pah_f1_mcc_blend_probe/manifests/pah_f1_mcc_blend_router_manifest_portable.json`
- Decision table: `06_Ensemble/Tunahan__2026-06-04_2259__pah_f1_mcc_blend_probe/metrics/pah_blend_decision_table.csv`
- Projection table: `06_Ensemble/Tunahan__2026-06-04_2259__pah_f1_mcc_blend_probe/metrics/combined_candidate_projection.csv`
- Smoke metrics: `06_Ensemble/Tunahan__2026-06-04_2259__pah_f1_mcc_blend_probe/metrics/pahblend_guarded_smoke_metrics.csv`

Packaged combined candidate:

- Run folder: `06_Ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/`
- Router manifest: `06_Ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/manifests/combined_router_manifest.json`
- MASTER guard manifest: `06_Ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/manifests/master_extratrees_guard_manifest.json`
- Four-panel smoke metrics: `06_Ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/metrics/combined_candidate_smoke_metrics.csv`
- Included artifacts: all required CatBoost models, schemas, and the MASTER ExtraTrees guard model.
- Decision: current strongest deployable challenger package. Use current unguarded router as fallback if final submission risk tolerance favors simpler routing.

MASTER ensemble diagnostic:

- Run folder: `06_Ensemble/Tunahan__2026-06-04_1515__master_router_ensemble_probe/`
- Result: current MASTER single member remains preferred; multi-member averaging did not improve F1-MCC objective.

Panel-wide robust selector:

- Run folder: `06_Ensemble/Tunahan__2026-06-04_1524__panel_robust_model_selector/`
- Result: all available deployable panel candidates were re-scanned; the current deployable router members were selected again with no metric delta.

## 2. Official-prior F1-MCC search result

Model search: `f1_mcc_prior_search`

- Best new candidate: `f1mcc_panelte_negw30_d4`
- Calibration: `sigmoid`
- Macro F1/MCC/Precision: `0.6672 / 0.5821 / 0.5989`
- MASTER precision/MCC: `0.4415 / 0.4255`
- PAH recall/MCC: `0.7188 / 0.4720`
- KANSER F1: `0.6493`
- CFTR F1: `0.8667`
- Main eligible: `False`

Decision: the search was useful as a diagnostic, but it did not beat the deployable panel-router. The deployable router remains the current best.

Artifacts:

- Candidate summary: `06_Ensemble/Tunahan__2026-06-04_1338__f1_mcc_prior_search/metrics/candidate_summary.csv`
- Search summary: `06_Ensemble/Tunahan__2026-06-04_1338__f1_mcc_prior_search/reports/f1_mcc_prior_search_summary.md`
- Script: `06_Ensemble/Tunahan__2026-06-04_1338__f1_mcc_prior_search/scripts/f1_mcc_prior_search.py`

## 3. Threshold challenger

Model: `robust_threshold_panel_router_challenger`

- Type: same deployable panel-router models, adjusted panel thresholds
- MASTER threshold: `0.775 -> 0.775`
- PAH threshold: `0.875 -> 0.850`
- KANSER threshold: `0.840 -> 0.840`
- CFTR threshold: `0.680 -> 0.410`
- Multi-seed macro F1: `0.7334 -> 0.7511`
- Multi-seed macro MCC: `0.5897 -> 0.6024`
- Multi-seed macro recall: `0.7466 -> 0.8054`
- Multi-seed macro precision: `0.7363 -> 0.7061`

Decision: challenger only. It improves F1/MCC/recall on multi-seed validation pools, but strict MASTER precision guardrail is not passed, so it does not automatically replace the current deployable router.

Artifacts:

- Run folder: `06_Ensemble/Tunahan__2026-06-04_1508__router_threshold_robustness/`
- Challenger manifest: `06_Ensemble/Tunahan__2026-06-04_1508__router_threshold_robustness/manifests/robust_threshold_router_manifest.json`
- Before/after table: `06_Ensemble/Tunahan__2026-06-04_1508__router_threshold_robustness/metrics/router_threshold_before_after.csv`
- Script: `06_Ensemble/Tunahan__2026-06-04_1508__router_threshold_robustness/scripts/router_threshold_robustness_search.py`

## 4. Previous robust ensemble

Model: `integrated_correlation_pruned_probability_ensemble`

- Type: 40-member CatBoost probability ensemble
- Proxy: `0.8600`
- Official-like F1/MCC: `0.6640 / 0.5493`
- Official-like precision: `0.6259`
- KANSER F1: `0.8108`
- PAH F1: `0.8258`
- CFTR F1: `0.8485`

Artifacts:

- Manifest: `06_Ensemble/Tunahan__2026-05-18_1650__integrated_correlation_pruned_probability_ensemble/manifests/best_integrated_ensemble.json`
- Decision table: `06_Ensemble/Tunahan__2026-05-18_1650__integrated_correlation_pruned_probability_ensemble/metrics/final_decision_table.csv`
- Full archive mirror: `90_Archive/tunahan_full_archive/2026-05-18_1650__Tunahan/outputs/integrated_tactical_night_run/night_run/`

## 5. Best proxy/single challenger

Model: `hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20`

- Type: CatBoost single model
- Proxy: `0.8697`
- Official-like F1/MCC: `0.6040 / 0.5366`
- Official-like precision: `0.5126`
- KANSER F1: `0.8182`
- PAH F1: `0.8129`
- CFTR F1: `0.9091`

Artifacts:

- Model: `01_CatBoost/Tunahan__2026-05-18_1650__hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20/models/ensemble_model_0_hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20_seed7.cbm`
- Schema: `01_CatBoost/Tunahan__2026-05-18_1650__hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20/schemas/ensemble_model_0_hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20_seed7.json`

## Validation Notes

- Hidden test data was not available locally.
- Scores are based on group-safe local validation, official-like benign-heavy validation, and panel no-overlap validation.
- The latest official-prior search used train / threshold_tune / lockbox_eval separation.
- Leakage check was clean: `Variant_ID` and `Label` were not used as model features.
