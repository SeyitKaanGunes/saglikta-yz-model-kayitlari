# Local refined mixed MCC-constrained candidates - seyitkaangunes_28.05.2026-17.14

## Amaç
`ensemble\seyitkaangunes_28.05.2026-17.10` run'ındaki raw/rank/logit panel seçimlerinin kendi transformlarını koruyarak ağırlık çevresinde lokal arama yapmak.

Selection mode: `pooled_mcc_constrained`.
Threshold policy: `best_f1_threshold`.
F1 constraint baseline: `ensemble\seyitkaangunes_28.05.2026-17.10`.
Minimum F1 constraint: `0.903485254692`.
Step/radius: `0.005` / `0.02`.

## Seçilen Panel Adayları
| dataset | source_transform | blend                                                                                                      | f1_best_f1_threshold | mcc_best_f1_threshold | balanced_accuracy_best_f1_threshold | tn_best_f1_threshold | fp_best_f1_threshold | fn_best_f1_threshold | tp_best_f1_threshold |
| ------- | ---------------- | ---------------------------------------------------------------------------------------------------------- | -------------------- | --------------------- | ----------------------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | none             | catboost_seed_ensemble:0.335+xgboost:0.110+extratrees:0.450+randomforest:0.105                             | 0.9468               | 0.6825                | 0.7802                              | 12                   | 9                    | 1                    | 89                   |
| kanser  | rank             | catboost_single_panel:0.485+catboost_seed_ensemble:0.060+xgboost:0.060+extratrees:0.220+randomforest:0.175 | 0.9195               | 0.7212                | 0.8378                              | 86                   | 34                   | 11                   | 257                  |
| master  | none             | catboost_single_panel:0.345+catboost_seed_ensemble:0.040+xgboost:0.285+extratrees:0.090+randomforest:0.240 | 0.8952               | 0.5502                | 0.7356                              | 406                  | 376                  | 103                  | 2046                 |
| pah     | rank             | catboost_single_panel:0.130+catboost_seed_ensemble:0.055+xgboost:0.150+extratrees:0.575+randomforest:0.090 | 0.9354               | 0.5316                | 0.7000                              | 26                   | 36                   | 6                    | 304                  |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7548         | 0.7064                  | 0.4268    | 0.8214   | 0.8949          | 0.7867       | 0.6262            | 614 | 371 | 393 | 2424 | 0.7991   | 0.7419            | 0.4804 | 0.8639 | 0.8673    | 0.8605 | 0.6234      |
| best_f1_threshold  | 0.8794         | 0.7634                  | 0.6214    | 0.9242   | 0.8825          | 0.9701       | 0.5567            | 530 | 455 | 121 | 2696 | 0.8485   | 0.7476            | 0.5758 | 0.9035 | 0.8556    | 0.9570 | 0.5381      |
| best_mcc_threshold | 0.8794         | 0.7634                  | 0.6214    | 0.9242   | 0.8825          | 0.9701       | 0.5567            | 530 | 455 | 121 | 2696 | 0.8485   | 0.7476            | 0.5758 | 0.9035 | 0.8556    | 0.9570 | 0.5381      |

## Frontier/Shortlist Özeti
| dataset | deduped_candidate_count | shortlist_count | best_shortlist_f1 | best_shortlist_mcc |
| ------- | ----------------------- | --------------- | ----------------- | ------------------ |
| cftr    | 5                       | 5               | 0.9468            | 0.6825             |
| kanser  | 7                       | 7               | 0.9195            | 0.7212             |
| master  | 103                     | 46              | 0.8953            | 0.5502             |
| pah     | 8                       | 8               | 0.9354            | 0.5316             |

## Dosyalar
- `all_local_mixed_candidates.csv`: lokal arama adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: kaynak run, kısıt ve local grid.
