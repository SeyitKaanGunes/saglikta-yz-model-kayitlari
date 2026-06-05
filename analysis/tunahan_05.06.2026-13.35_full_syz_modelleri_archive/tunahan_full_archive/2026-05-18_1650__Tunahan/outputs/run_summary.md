# Report-Aligned Run Summary

## Preprocessing

- Excluded columns: `Variant_ID`, `Label`
- Categorical columns: 8
- Numeric missing-indicator columns filled with 1.0: 77
- Other numeric missing values filled with 0.0
- Categorical missing values filled with `NA`

## Data Quality

| Dataset | Rows | Label 0 | Label 1 | Missing feature rate | Duplicate Variant_ID rows |
|---|---:|---:|---:|---:|---:|
| MASTER | 2931 | 782 | 2149 | 55.26% | 0 |
| KANSER | 388 | 120 | 268 | 57.50% | 0 |
| PAH | 372 | 62 | 310 | 54.61% | 0 |
| CFTR | 111 | 21 | 90 | 30.45% | 0 |

## Metrics

| Scope | Eval rows | Threshold | F1 | PR-AUC | ROC-AUC | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| MASTER_stratified_validation_default | 587 | 0.50 | 0.8753 | 0.9376 | 0.8647 | 0.8857 | 0.8651 |
| MASTER_stratified_validation_tuned | 587 | 0.38 | 0.8951 | 0.9376 | 0.8647 | 0.8605 | 0.9326 |
| KANSER_stratified_validation_default | 78 | 0.50 | 0.9204 | 0.9235 | 0.8750 | 0.8814 | 0.9630 |
| KANSER_stratified_validation_tuned | 78 | 0.11 | 0.9310 | 0.9235 | 0.8750 | 0.8710 | 1.0000 |
| PAH_stratified_validation_default | 75 | 0.50 | 0.9173 | 0.9095 | 0.6836 | 0.8592 | 0.9839 |
| PAH_stratified_validation_tuned | 75 | 0.40 | 0.9254 | 0.9095 | 0.6836 | 0.8611 | 1.0000 |
| CFTR_stratified_validation_default | 23 | 0.50 | 0.8947 | 0.9186 | 0.6842 | 0.8947 | 0.8947 |
| CFTR_stratified_validation_tuned | 23 | 0.32 | 0.9268 | 0.9186 | 0.6842 | 0.8636 | 1.0000 |
| KANSER_external_no_master_variant_overlap_default_0_5 | 142 | 0.50 | 0.7500 | 0.8548 | 0.9260 | 0.6269 | 0.9333 |
| KANSER_external_no_master_variant_overlap_master_repeated_median_threshold | 142 | 0.34 | 0.7097 | 0.8548 | 0.9260 | 0.5570 | 0.9778 |
| PAH_external_no_master_variant_overlap_default_0_5 | 117 | 0.50 | 0.8344 | 0.8282 | 0.8094 | 0.7590 | 0.9265 |
| PAH_external_no_master_variant_overlap_master_repeated_median_threshold | 117 | 0.34 | 0.8072 | 0.8282 | 0.8094 | 0.6837 | 0.9853 |
| CFTR_external_no_master_variant_overlap_default_0_5 | 34 | 0.50 | 0.8125 | 0.9481 | 0.9481 | 0.8667 | 0.7647 |
| CFTR_external_no_master_variant_overlap_master_repeated_median_threshold | 34 | 0.34 | 0.9189 | 0.9481 | 0.9481 | 0.8500 | 1.0000 |

## Logistic Regression Baseline

| Scope | Threshold | F1 | PR-AUC | ROC-AUC | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| MASTER_logistic_regression_default_0_5 | 0.50 | 0.8264 | 0.8899 | 0.7989 | 0.8711 | 0.7860 |
| MASTER_logistic_regression_validation_f1_tuned | 0.06 | 0.8708 | 0.8899 | 0.7989 | 0.7887 | 0.9721 |

## Repeated Benchmark Summary

| Dataset | Mode | F1 mean | F1 std | PR-AUC mean | ROC-AUC mean | Threshold mean |
|---|---|---:|---:|---:|---:|---:|
| CFTR | default_0_5 | 0.9296 | 0.0249 | 0.9634 | 0.8592 | 0.500 |
| CFTR | validation_f1_tuned | 0.9553 | 0.0242 | 0.9634 | 0.8592 | 0.537 |
| KANSER | default_0_5 | 0.9089 | 0.0214 | 0.9462 | 0.9027 | 0.500 |
| KANSER | validation_f1_tuned | 0.9236 | 0.0133 | 0.9462 | 0.9027 | 0.326 |
| MASTER | default_0_5 | 0.8751 | 0.0101 | 0.9297 | 0.8582 | 0.500 |
| MASTER | validation_f1_tuned | 0.8998 | 0.0068 | 0.9297 | 0.8582 | 0.320 |
| PAH | default_0_5 | 0.9149 | 0.0176 | 0.9349 | 0.7519 | 0.500 |
| PAH | validation_f1_tuned | 0.9336 | 0.0092 | 0.9349 | 0.7519 | 0.277 |

## Final Threshold

The default decision threshold remains `0.500`. A high-recall tuned threshold of `0.335` is also exported for panel analysis. The tuned threshold is the median of repeated MASTER validation F1-optimal thresholds.

## Protocol Note

Gene-based validation from the project report cannot be reproduced with these anonymized files because no gene identifier is available. The pipeline uses stratified validation and external panel checks on rows that do not overlap with master by `Variant_ID`.
