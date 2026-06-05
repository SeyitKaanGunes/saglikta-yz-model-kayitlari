# Perfection Experiment Summary

Official-like validation, MCC tracking, aggregate features, panel thresholds, and ensemble manifests were generated.
Panel no-overlap oracle thresholds are kept only as diagnostics; final thresholds come from official-like validation splits.

## Best Candidates

| candidate | model_type | missing_strategy | use_aggregates | balanced_master_f1 | official_master_f1 | official_master_mcc | panel_external_default_mean_f1 | panel_internal_official_mean_f1 | worst_panel_external_f1 | legacy_objective | selection_objective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top5_probability_average | Ensemble:average | mixed | True | 0.9058 | 0.4980 | 0.4173 | 0.7982 | 0.6787 | 0.7304 | 0.8520 | 0.6419 |
| top5_rank_average | Ensemble:rank_average | mixed | True | 0.9058 | 0.4884 | 0.4079 | 0.7909 | 0.6772 | 0.7241 | 0.8483 | 0.6355 |
| extratrees_zero_flags_agg | ExtraTrees | zero_plus_missing_flags | True | 0.8797 | 0.4747 | 0.3886 | 0.8029 | 0.7063 | 0.7040 | 0.8413 | 0.6350 |
| regularized_depth5_zero_flags | CatBoost | zero_plus_missing_flags | False | 0.9027 | 0.4775 | 0.3826 | 0.8231 | 0.6367 | 0.7368 | 0.8629 | 0.6288 |
| regularized_depth5_zero_flags_agg | CatBoost | zero_plus_missing_flags | True | 0.9018 | 0.4930 | 0.4012 | 0.7852 | 0.6322 | 0.7241 | 0.8435 | 0.6256 |
| logistic_zero_flags_agg | LogisticRegression | zero_plus_missing_flags | True | 0.8815 | 0.3434 | 0.2139 | 0.7412 | 0.5902 | 0.6949 | 0.8114 | 0.5331 |

## Exported Final Artifacts

- Best single: `regularized_depth5_zero_flags`
- Best single model: `models/best_single.cbm`
- Ensemble manifest: `ensemble_manifest.json`
- Prediction columns include `prediction`, `probability_pathogenic`, `threshold_used`, and `panel`.

## Optional Dependencies

| package | available | role |
| --- | --- | --- |
| lightgbm | False | optional comparison model |
| xgboost | False | optional comparison model |
