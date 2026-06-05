# Perfection Experiment Summary

Official-like validation, MCC tracking, aggregate features, panel thresholds, and ensemble manifests were generated.
Panel no-overlap oracle thresholds are kept only as diagnostics; final thresholds come from official-like validation splits.

## Best Candidates

| candidate | model_type | missing_strategy | use_aggregates | balanced_master_f1 | official_master_f1 | official_master_mcc | panel_external_default_mean_f1 | panel_internal_official_mean_f1 | worst_panel_external_f1 | legacy_objective | selection_objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top5_probability_average | Ensemble:average | mixed | True | 0.8984 | 0.5263 | 0.4449 | 0.8019 | 0.6757 | 0.7375 | 0.8501 | 0.6542 |
| top5_rank_average | Ensemble:rank_average | mixed | True | 0.8975 | 0.5277 | 0.4439 | 0.7738 | 0.6835 | 0.7273 | 0.8357 | 0.6490 |
| group_fill_depth5_agg | CatBoost | group_fill_flags | True | 0.8945 | 0.5148 | 0.4321 | 0.8060 | 0.6395 | 0.7380 | 0.8503 | 0.6422 |
| fast_depth5_nan_flags_agg | CatBoost | nan_plus_missing_flags | True | 0.8979 | 0.5249 | 0.4427 | 0.8035 | 0.6068 | 0.7376 | 0.8507 | 0.6400 |
| high_missing_flags_depth4_agg | CatBoost | high_missing_flags | True | 0.8960 | 0.5178 | 0.4360 | 0.7999 | 0.6272 | 0.7378 | 0.8479 | 0.6398 |
| regularized_depth5_zero_flags_agg | CatBoost | zero_plus_missing_flags | True | 0.8976 | 0.5111 | 0.4230 | 0.8002 | 0.6267 | 0.7361 | 0.8489 | 0.6364 |
| fast_depth5_nan_flags | CatBoost | nan_plus_missing_flags | False | 0.9003 | 0.5082 | 0.4208 | 0.8069 | 0.6152 | 0.7289 | 0.8536 | 0.6347 |
| extratrees_zero_flags_agg | ExtraTrees | zero_plus_missing_flags | True | 0.8858 | 0.4941 | 0.4060 | 0.8022 | 0.6586 | 0.7097 | 0.8440 | 0.6344 |
| longer_depth6_catboost_nan | CatBoost | catboost_nan | False | 0.8980 | 0.5060 | 0.4191 | 0.8048 | 0.5907 | 0.7316 | 0.8514 | 0.6282 |
| report_default_catboost_nan | CatBoost | catboost_nan | False | 0.8989 | 0.5055 | 0.4177 | 0.8058 | 0.5880 | 0.7443 | 0.8524 | 0.6277 |
| report_default_zero_flags | CatBoost | zero_plus_missing_flags | False | 0.8976 | 0.4892 | 0.4006 | 0.8063 | 0.6147 | 0.7474 | 0.8520 | 0.6256 |
| regularized_depth5_zero_flags | CatBoost | zero_plus_missing_flags | False | 0.8946 | 0.5013 | 0.4129 | 0.8001 | 0.5815 | 0.7316 | 0.8473 | 0.6225 |

## Exported Final Artifacts

- Best single: `group_fill_depth5_agg`
- Best single model: `models/best_single.cbm`
- Best legacy-objective checkpoint: `models/best_legacy_objective_seed404.cbm`
- Best legacy-objective score: `0.8637` with `fast_depth5_nan_flags`, seed `404`
- Ensemble manifest: `ensemble_manifest.json`
- Prediction columns include `prediction`, `probability_pathogenic`, `threshold_used`, and `panel`.

## Optional Dependencies

| package | available | role |
| --- | --- | --- |
| lightgbm | False | optional comparison model |
| xgboost | False | optional comparison model |
