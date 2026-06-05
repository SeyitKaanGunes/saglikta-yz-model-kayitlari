# Guarded Router Final Candidate

This package is a deploy smoke candidate, not an official hidden-test result.

Manifest: `/Users/ytuna/Desktop/SYZ/outputs/guarded_router_final_candidate/manifests/guarded_router_final_candidate_manifest.json`

## Smoke Metrics On Local Labelled CSVs

| panel | f1 | mcc | precision | recall | specificity | guard_applied | guard_flips_to_benign | f1_before_guard | mcc_before_guard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MASTER | 0.6395 | 0.3995 | 0.9679 | 0.4774 | 0.9565 | True | 19 | 0.6419 | 0.3917 |
| KANSER | 0.7643 | 0.5653 | 0.9882 | 0.6231 | 0.9833 | False | 0 | 0.7643 | 0.5653 |
| PAH | 0.4343 | 0.2452 | 1.0000 | 0.2774 | 1.0000 | False | 0 | 0.4343 | 0.2452 |
| CFTR | 0.7755 | 0.4963 | 1.0000 | 0.6333 | 1.0000 | False | 0 | 0.7755 | 0.4963 |

## Multi-Seed MASTER Guard Validation

| guard_name | seeds | mean_base_f1 | mean_guard_f1 | mean_delta_f1 | mean_base_mcc | mean_guard_mcc | mean_delta_mcc | mean_delta_precision | mean_delta_recall | f1_win_rate | mcc_win_rate | both_win_rate | mean_guard_threshold | median_guard_threshold | selector_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extratrees_guard | 8 | 0.5061 | 0.5240 | 0.0179 | 0.4228 | 0.4506 | 0.0278 | 0.0551 | -0.0181 | 1.0000 | 1.0000 | 1.0000 | 0.3400 | 0.3500 | 0.3986 |
| logistic_guard | 8 | 0.5061 | 0.5152 | 0.0091 | 0.4228 | 0.4444 | 0.0216 | 0.0656 | -0.0422 | 0.6250 | 0.8750 | 0.6250 | 0.2925 | 0.2800 | 0.3909 |

## Official-Like Before/After

| scenario | panel | guard_name | f1 | mcc | precision | recall | specificity | fp | fn | macro_f1 | macro_mcc | macro_precision | macro_recall | macro_specificity | total_fp | total_fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_router | MASTER | none | 0.6484 | 0.5871 | 0.5960 | 0.7108 | 0.9200 | 40 | 24 | 0.8275 | 0.7300 | 0.8079 | 0.8540 | 0.8854 | 63 | 36 |
| current_router | PAH | none | 0.8611 | 0.6474 | 0.8158 | 0.9118 | 0.7143 | 14 | 6 | 0.8275 | 0.7300 | 0.8079 | 0.8540 | 0.8854 | 63 | 36 |
| current_router | KANSER | none | 0.8632 | 0.7972 | 0.8200 | 0.9111 | 0.9072 | 9 | 4 | 0.8275 | 0.7300 | 0.8079 | 0.8540 | 0.8854 | 63 | 36 |
| current_router | CFTR | none | 0.9375 | 0.8885 | 1.0000 | 0.8824 | 1.0000 | 0 | 2 | 0.8275 | 0.7300 | 0.8079 | 0.8540 | 0.8854 | 63 | 36 |
| master_extratrees_guard_router | MASTER | extratrees_guard | 0.6824 | 0.6284 | 0.6667 | 0.6988 | 0.9420 | 29 | 25 | 0.8360 | 0.7404 | 0.8256 | 0.8510 | 0.8909 | 52 | 37 |
| master_extratrees_guard_router | PAH | none | 0.8611 | 0.6474 | 0.8158 | 0.9118 | 0.7143 | 14 | 6 | 0.8360 | 0.7404 | 0.8256 | 0.8510 | 0.8909 | 52 | 37 |
| master_extratrees_guard_router | KANSER | none | 0.8632 | 0.7972 | 0.8200 | 0.9111 | 0.9072 | 9 | 4 | 0.8360 | 0.7404 | 0.8256 | 0.8510 | 0.8909 | 52 | 37 |
| master_extratrees_guard_router | CFTR | none | 0.9375 | 0.8885 | 1.0000 | 0.8824 | 1.0000 | 0 | 2 | 0.8360 | 0.7404 | 0.8256 | 0.8510 | 0.8909 | 52 | 37 |
