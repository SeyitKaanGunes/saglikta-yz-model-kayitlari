# Router Signature Guard Multi-Seed Validation

Goal: keep F1 as priority while checking whether MASTER guard also raises MCC across seeds.

## Guard Stability Summary

| guard_name | seeds | mean_base_f1 | mean_guard_f1 | mean_delta_f1 | mean_base_mcc | mean_guard_mcc | mean_delta_mcc | mean_delta_precision | mean_delta_recall | f1_win_rate | mcc_win_rate | both_win_rate | mean_guard_threshold | median_guard_threshold | selector_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extratrees_guard | 8 | 0.5061 | 0.5240 | 0.0179 | 0.4228 | 0.4506 | 0.0278 | 0.0551 | -0.0181 | 1.0000 | 1.0000 | 1.0000 | 0.3400 | 0.3500 | 0.3986 |
| logistic_guard | 8 | 0.5061 | 0.5152 | 0.0091 | 0.4228 | 0.4444 | 0.0216 | 0.0656 | -0.0422 | 0.6250 | 0.8750 | 0.6250 | 0.2925 | 0.2800 | 0.3909 |

## Per Seed Detail

| guard_name | seeds | model_id | seed | base_f1 | guard_f1 | delta_f1 | base_mcc | guard_mcc | delta_mcc | base_precision | guard_precision | delta_precision | base_recall | guard_recall | delta_recall | base_fp | guard_fp | base_fn | guard_fn | guard_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extratrees_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed7__final | 7 | 0.4875 | 0.5065 | 0.0190 | 0.4065 | 0.4337 | 0.0272 | 0.5065 | 0.5493 | 0.0428 | 0.4699 | 0.4699 | 0.0000 | 38 | 32 | 44 | 44 | 0.2600 |
| extratrees_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed13__final | 13 | 0.4884 | 0.5122 | 0.0238 | 0.4003 | 0.4324 | 0.0321 | 0.4719 | 0.5185 | 0.0466 | 0.5060 | 0.5060 | 0.0000 | 47 | 39 | 41 | 41 | 0.3100 |
| extratrees_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed42__final | 42 | 0.4172 | 0.4400 | 0.0228 | 0.3226 | 0.3611 | 0.0385 | 0.4250 | 0.4925 | 0.0675 | 0.4096 | 0.3976 | -0.0120 | 46 | 34 | 49 | 50 | 0.4200 |
| extratrees_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed101__final | 101 | 0.4469 | 0.4540 | 0.0071 | 0.3485 | 0.3654 | 0.0168 | 0.4167 | 0.4625 | 0.0458 | 0.4819 | 0.4458 | -0.0361 | 56 | 43 | 43 | 46 | 0.3200 |
| extratrees_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed202__final | 202 | 0.5393 | 0.5399 | 0.0006 | 0.4582 | 0.4652 | 0.0070 | 0.5053 | 0.5500 | 0.0447 | 0.5783 | 0.5301 | -0.0482 | 47 | 36 | 35 | 39 | 0.3500 |
| extratrees_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed404__final | 404 | 0.6484 | 0.6824 | 0.0340 | 0.5871 | 0.6284 | 0.0413 | 0.5960 | 0.6667 | 0.0707 | 0.7108 | 0.6988 | -0.0120 | 40 | 29 | 24 | 25 | 0.3500 |
| extratrees_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed777__final | 777 | 0.5125 | 0.5170 | 0.0045 | 0.4355 | 0.4536 | 0.0181 | 0.5325 | 0.5938 | 0.0613 | 0.4940 | 0.4578 | -0.0361 | 36 | 26 | 42 | 45 | 0.3600 |
| extratrees_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed2026__final | 2026 | 0.5087 | 0.5399 | 0.0312 | 0.4237 | 0.4652 | 0.0415 | 0.4889 | 0.5500 | 0.0611 | 0.5301 | 0.5301 | 0.0000 | 46 | 36 | 39 | 39 | 0.3500 |
| logistic_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed7__final | 7 | 0.4875 | 0.4865 | -0.0010 | 0.4065 | 0.4171 | 0.0106 | 0.5065 | 0.5538 | 0.0474 | 0.4699 | 0.4337 | -0.0361 | 38 | 29 | 44 | 47 | 0.2600 |
| logistic_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed13__final | 13 | 0.4884 | 0.5062 | 0.0178 | 0.4003 | 0.4267 | 0.0264 | 0.4719 | 0.5190 | 0.0471 | 0.5060 | 0.4940 | -0.0120 | 47 | 38 | 41 | 42 | 0.2700 |
| logistic_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed42__final | 42 | 0.4172 | 0.4490 | 0.0318 | 0.3226 | 0.3751 | 0.0525 | 0.4250 | 0.5156 | 0.0906 | 0.4096 | 0.3976 | -0.0120 | 46 | 31 | 49 | 50 | 0.3700 |
| logistic_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed101__final | 101 | 0.4469 | 0.4459 | -0.0011 | 0.3485 | 0.3608 | 0.0122 | 0.4167 | 0.4730 | 0.0563 | 0.4819 | 0.4217 | -0.0602 | 56 | 39 | 43 | 48 | 0.2700 |
| logistic_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed202__final | 202 | 0.5393 | 0.5432 | 0.0039 | 0.4582 | 0.4698 | 0.0115 | 0.5053 | 0.5570 | 0.0517 | 0.5783 | 0.5301 | -0.0482 | 47 | 35 | 35 | 39 | 0.3100 |
| logistic_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed404__final | 404 | 0.6484 | 0.6329 | -0.0154 | 0.5871 | 0.5765 | -0.0106 | 0.5960 | 0.6667 | 0.0707 | 0.7108 | 0.6024 | -0.1084 | 40 | 25 | 24 | 33 | 0.3300 |
| logistic_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed777__final | 777 | 0.5125 | 0.5175 | 0.0050 | 0.4355 | 0.4598 | 0.0242 | 0.5325 | 0.6167 | 0.0842 | 0.4940 | 0.4458 | -0.0482 | 36 | 23 | 42 | 46 | 0.2900 |
| logistic_guard | 1 | hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed2026__final | 2026 | 0.5087 | 0.5409 | 0.0322 | 0.4237 | 0.4692 | 0.0454 | 0.4889 | 0.5658 | 0.0769 | 0.5301 | 0.5181 | -0.0120 | 46 | 33 | 39 | 40 | 0.2400 |
