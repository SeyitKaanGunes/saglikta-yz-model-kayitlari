# Score Maximization Summary

Rapor dışı agresif skor araması tamamlandı. Panel no-overlap oracle thresholdları final threshold politikasına alınmadı.

## Best Candidates

| candidate | model_type | training_pool | feature_recipe | feature_subset | use_target_encoding | balanced_master_f1 | official_like_f1 | official_like_mcc | panel_no_overlap_default_mean_f1 | worst_panel_f1 | leaderboard_proxy | official_like_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| best_ensemble | WeightedCatBoostEnsemble | mixed | mixed | mixed | True | 0.8999 | 0.5241 | 0.4384 | 0.8238 | 0.7568 | 0.8618 | 0.5367 |
| report_default_zero_panelpool | CatBoost | master_plus_panel_no_overlap | basic_agg | all | False | 0.8996 | 0.5099 | 0.4244 | 0.8138 | 0.7501 | 0.8567 | 0.5255 |
| regularized_depth5_te_all_labeled | CatBoost | all_labeled_dedup | score_max_stats | top300 | True | 0.8933 | 0.4836 | 0.4035 | 0.7989 | 0.7467 | 0.8461 | 0.5117 |
| group_fill_depth5_te_panelweighted | CatBoost | panel_weighted_all_labeled | score_max_stats | group_protected_top200 | True | 0.8986 | 0.4860 | 0.3916 | 0.7996 | 0.7424 | 0.8491 | 0.5094 |
| fast_depth5_nan_flags_scoremax | CatBoost | master_only | score_max_stats | all | False | 0.8982 | 0.4778 | 0.3862 | 0.8066 | 0.7336 | 0.8524 | 0.5039 |
| extratrees_zero_flags_scoremax | extratrees | master_only | score_max_stats | all | False | 0.8849 | nan | nan | nan | nan | nan | nan |
| logistic_zero_flags_scoremax | logistic | master_only | score_max_stats | all | False | 0.8570 | nan | nan | nan | nan | nan | nan |

## Best Seed Leaderboard Proxy

| candidate | seed | balanced_master_f1 | panel_no_overlap_default_mean_f1 | leaderboard_proxy |
| --- | --- | --- | --- | --- |
| report_default_zero_panelpool | 123 | 0.8999 | 0.8238 | 0.8618 |
| fast_depth5_nan_flags_scoremax | 42 | 0.8953 | 0.8102 | 0.8527 |
| group_fill_depth5_te_panelweighted | 123 | 0.9036 | 0.8018 | 0.8527 |
| fast_depth5_nan_flags_scoremax | 123 | 0.9012 | 0.8030 | 0.8521 |
| report_default_zero_panelpool | 42 | 0.8993 | 0.8038 | 0.8516 |
| regularized_depth5_te_all_labeled | 123 | 0.8989 | 0.7996 | 0.8492 |
| group_fill_depth5_te_panelweighted | 42 | 0.8937 | 0.7973 | 0.8455 |
| regularized_depth5_te_all_labeled | 42 | 0.8877 | 0.7982 | 0.8429 |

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
