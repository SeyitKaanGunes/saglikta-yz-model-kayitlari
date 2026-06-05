# Frozen Pseudo-Hidden Holdout Validation - alperen_05.06.2026-11.35_current_default_frozen_holdout_validation

## Protocol

- Holdout fraction: `0.20`
- Split seed: `20260605`
- Split unit: `dataset + y_true + Variant_ID`, stratified inside each panel and label.
- Thresholds are selected only on the `dev` split and then applied unchanged to the frozen holdout.
- This is stronger than an all-OOF fold audit, but it is still pseudo-hidden because candidates were created before this audit.

## Decision

- Recommendation: `keep_current_default`
- Evidence label: `no_holdout_degradation_only`
- Selected default: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0`
- Holdout F1@80 delta vs reference: `0.000000`
- Holdout MCC@80 delta vs reference: `0.000000`
- Holdout specificity delta vs reference: `0.000000`
- Holdout FP/FN delta vs reference: `0/0`
- Current default changed/fixed/new-error counts: `0/0/0`

## Split Counts

| dataset   | split   |   y_true |    n |
|:----------|:--------|---------:|-----:|
| cftr      | dev     |        0 |   17 |
| cftr      | dev     |        1 |   72 |
| cftr      | holdout |        0 |    4 |
| cftr      | holdout |        1 |   18 |
| kanser    | dev     |        0 |   96 |
| kanser    | dev     |        1 |  214 |
| kanser    | holdout |        0 |   24 |
| kanser    | holdout |        1 |   54 |
| master    | dev     |        0 |  626 |
| master    | dev     |        1 | 1719 |
| master    | holdout |        0 |  156 |
| master    | holdout |        1 |  430 |
| pah       | dev     |        0 |   50 |
| pah       | dev     |        1 |  248 |
| pah       | holdout |        0 |   12 |
| pah       | holdout |        1 |   62 |

## Holdout Summary

| run                                                                                        | scope             |   f1_prior_80 |   mcc_prior_80 |   specificity |   recall |   fp |   fn |
|:-------------------------------------------------------------------------------------------|:------------------|--------------:|---------------:|--------------:|---------:|-----:|-----:|
| reference                                                                                  | macro_equal_panel |      0.93802  |       0.666123 |      0.641026 | 0.962295 |   80 |   35 |
| reference                                                                                  | pooled_all_rows   |      0.919559 |       0.566795 |      0.591837 | 0.937943 |   80 |   35 |
| ensemble/alperen_05.06.2026-00.58_registry_stack_fn0                                       | macro_equal_panel |      0.93802  |       0.666123 |      0.641026 | 0.962295 |   80 |   35 |
| ensemble/alperen_05.06.2026-00.58_registry_stack_fn0                                       | pooled_all_rows   |      0.919559 |       0.566795 |      0.591837 | 0.937943 |   80 |   35 |
| ensemble/alperen_05.06.2026-00.02_registry_stack_fn2                                       | macro_equal_panel |      0.93802  |       0.666123 |      0.641026 | 0.962295 |   80 |   35 |
| ensemble/alperen_05.06.2026-00.02_registry_stack_fn2                                       | pooled_all_rows   |      0.919559 |       0.566795 |      0.591837 | 0.937943 |   80 |   35 |
| analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration | macro_equal_panel |      0.938147 |       0.668431 |      0.663462 | 0.957682 |   78 |   37 |
| analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration | pooled_all_rows   |      0.918829 |       0.56743  |      0.602041 | 0.934397 |   78 |   37 |

## Holdout Delta vs Reference

| run                                                                                        |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:-------------------------------------------------------------------------------------------|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| reference                                                                                  |             0       |             0        |            0        |          0 |          0 |
| ensemble/alperen_05.06.2026-00.58_registry_stack_fn0                                       |             0       |             0        |            0        |          0 |          0 |
| ensemble/alperen_05.06.2026-00.02_registry_stack_fn2                                       |             0       |             0        |            0        |          0 |          0 |
| analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration |            -0.00073 |             0.000635 |            0.010204 |         -2 |          2 |

## Holdout Prediction Change Summary

| candidate_run                                                                              |   changed_prediction_count |   fixed_error_count |   new_error_count |   error_flip_count |
|:-------------------------------------------------------------------------------------------|---------------------------:|--------------------:|------------------:|-------------------:|
| analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration |                          4 |                   2 |                 2 |                  0 |
| ensemble/alperen_05.06.2026-00.02_registry_stack_fn2                                       |                          2 |                   1 |                 1 |                  0 |
| ensemble/alperen_05.06.2026-00.58_registry_stack_fn0                                       |                          0 |                   0 |                 0 |                  0 |

