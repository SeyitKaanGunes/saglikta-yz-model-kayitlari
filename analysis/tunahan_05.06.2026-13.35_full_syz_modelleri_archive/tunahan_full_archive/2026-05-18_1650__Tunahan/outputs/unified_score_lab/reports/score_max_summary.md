# Score Maximization Summary

Rapor dışı agresif skor araması tamamlandı. Panel no-overlap oracle thresholdları final threshold politikasına alınmadı.

## Best Candidates

| candidate | model_type | training_pool | feature_recipe | feature_subset | use_target_encoding | balanced_master_f1 | official_like_f1 | official_like_mcc | panel_no_overlap_default_mean_f1 | worst_panel_f1 | leaderboard_proxy | official_like_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| best_ensemble | WeightedCatBoostEnsemble | mixed | mixed | mixed | True | 0.8964 | 0.5182 | 0.4343 | 0.8221 | 0.7735 | 0.8593 | 0.5418 |
| random_6_group_fill_flags_panel_weighted_all_labeled_d5 | CatBoost | panel_weighted_all_labeled | score_max_stats | top300 | True | 0.8894 | 0.5074 | 0.4197 | 0.8319 | 0.7962 | 0.8607 | 0.5367 |
| report_default_zero_panelpool | CatBoost | master_plus_panel_no_overlap | basic_agg | all | False | 0.9010 | 0.5181 | 0.4345 | 0.8116 | 0.7519 | 0.8563 | 0.5352 |
| random_10_zero_plus_missing_flags_master_only_d5 | CatBoost | master_only | score_max_stats | top300 | True | 0.9014 | 0.5182 | 0.4350 | 0.7955 | 0.7280 | 0.8484 | 0.5338 |
| random_14_zero_plus_missing_flags_master_only_d6 | CatBoost | master_only | score_max_stats | top100 | False | 0.9000 | 0.5130 | 0.4330 | 0.7992 | 0.7318 | 0.8496 | 0.5326 |
| random_17_zero_plus_missing_flags_panel_weighted_all_labeled_d5 | CatBoost | panel_weighted_all_labeled | basic_agg | top300 | False | 0.8884 | 0.5014 | 0.4160 | 0.8315 | 0.7844 | 0.8600 | 0.5315 |
| regularized_depth5_te_all_labeled | CatBoost | all_labeled_dedup | score_max_stats | top300 | True | 0.8958 | 0.4989 | 0.4141 | 0.7971 | 0.7442 | 0.8464 | 0.5194 |
| extratrees_zero_flags_scoremax | extratrees | master_only | score_max_stats | all | False | 0.8907 | nan | nan | nan | nan | nan | nan |
| logistic_zero_flags_scoremax | logistic | master_only | score_max_stats | all | False | 0.8574 | nan | nan | nan | nan | nan | nan |

## Best Seed Leaderboard Proxy

| candidate | seed | balanced_master_f1 | panel_no_overlap_default_mean_f1 | leaderboard_proxy |
| --- | --- | --- | --- | --- |
| random_6_group_fill_flags_panel_weighted_all_labeled_d5 | 7 | 0.9011 | 0.8333 | 0.8672 |
| random_17_zero_plus_missing_flags_panel_weighted_all_labeled_d5 | 2026 | 0.9068 | 0.8273 | 0.8670 |
| random_17_zero_plus_missing_flags_panel_weighted_all_labeled_d5 | 42 | 0.8884 | 0.8430 | 0.8657 |
| random_6_group_fill_flags_panel_weighted_all_labeled_d5 | 19 | 0.8974 | 0.8334 | 0.8654 |
| random_17_zero_plus_missing_flags_panel_weighted_all_labeled_d5 | 123 | 0.8913 | 0.8344 | 0.8628 |
| report_default_zero_panelpool | 123 | 0.8999 | 0.8238 | 0.8618 |
| report_default_zero_panelpool | 19 | 0.9031 | 0.8204 | 0.8618 |
| random_10_zero_plus_missing_flags_master_only_d5 | 19 | 0.9050 | 0.8169 | 0.8609 |

## Exports

- Best leaderboard proxy model: `models/best_leaderboard_proxy.cbm`
- Best official-like model: `models/best_official_like.cbm`
- Best weighted ensemble manifest: `ensemble_manifest.json`

## Optional Dependencies

| package | available | role |
| --- | --- | --- |
| lightgbm | False | optional diversity/search dependency |
| xgboost | False | optional diversity/search dependency |
| optuna | False | optional diversity/search dependency |
| scipy | True | optional diversity/search dependency |
