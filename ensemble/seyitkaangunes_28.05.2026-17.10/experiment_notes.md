# Local refined mixed MCC-constrained candidates - seyitkaangunes_28.05.2026-17.10

## Amaç
`ensemble\seyitkaangunes_28.05.2026-16.47` run'ındaki raw/rank/logit panel seçimlerinin kendi transformlarını koruyarak ağırlık çevresinde lokal arama yapmak.

Selection mode: `pooled_mcc_constrained`.
Threshold policy: `best_f1_threshold`.
F1 constraint baseline: `ensemble\seyitkaangunes_28.05.2026-16.33`.
Minimum F1 constraint: `0.903483913986`.
Step/radius: `0.01` / `0.05`.

## Seçilen Panel Adayları
| dataset | source_transform | blend                                                                                                 | f1_best_f1_threshold | mcc_best_f1_threshold | balanced_accuracy_best_f1_threshold | tn_best_f1_threshold | fp_best_f1_threshold | fn_best_f1_threshold | tp_best_f1_threshold |
| ------- | ---------------- | ----------------------------------------------------------------------------------------------------- | -------------------- | --------------------- | ----------------------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | none             | catboost_seed_ensemble:0.35+xgboost:0.10+extratrees:0.43+randomforest:0.12                            | 0.9468               | 0.6825                | 0.7802                              | 12                   | 9                    | 1                    | 89                   |
| kanser  | rank             | catboost_single_panel:0.50+catboost_seed_ensemble:0.04+xgboost:0.06+extratrees:0.22+randomforest:0.18 | 0.9195               | 0.7212                | 0.8378                              | 86                   | 34                   | 11                   | 257                  |
| master  | none             | catboost_single_panel:0.36+catboost_seed_ensemble:0.02+xgboost:0.29+extratrees:0.11+randomforest:0.22 | 0.8952               | 0.5502                | 0.7356                              | 406                  | 376                  | 103                  | 2046                 |
| pah     | rank             | catboost_single_panel:0.13+catboost_seed_ensemble:0.06+xgboost:0.15+extratrees:0.56+randomforest:0.10 | 0.9354               | 0.5316                | 0.7000                              | 26                   | 36                   | 6                    | 304                  |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7534         | 0.7055                  | 0.4249    | 0.8200   | 0.8947          | 0.7847       | 0.6262            | 614 | 371 | 396 | 2421 | 0.7983   | 0.7414            | 0.4789 | 0.8633 | 0.8671    | 0.8594 | 0.6234      |
| best_f1_threshold  | 0.8794         | 0.7634                  | 0.6214    | 0.9242   | 0.8825          | 0.9701       | 0.5567            | 530 | 455 | 121 | 2696 | 0.8485   | 0.7476            | 0.5758 | 0.9035 | 0.8556    | 0.9570 | 0.5381      |
| best_mcc_threshold | 0.8794         | 0.7634                  | 0.6214    | 0.9242   | 0.8825          | 0.9701       | 0.5567            | 530 | 455 | 121 | 2696 | 0.8485   | 0.7476            | 0.5758 | 0.9035 | 0.8556    | 0.9570 | 0.5381      |

## Frontier/Shortlist Özeti
| dataset | deduped_candidate_count | shortlist_count | best_shortlist_f1 | best_shortlist_mcc |
| ------- | ----------------------- | --------------- | ----------------- | ------------------ |
| cftr    | 5                       | 5               | 0.9468            | 0.6825             |
| kanser  | 14                      | 14              | 0.9195            | 0.7212             |
| master  | 151                     | 57              | 0.8953            | 0.5505             |
| pah     | 19                      | 19              | 0.9354            | 0.5316             |

## Dosyalar
- `all_local_mixed_candidates.csv`: lokal arama adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: kaynak run, kısıt ve local grid.
