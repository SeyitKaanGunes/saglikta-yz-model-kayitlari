# Local refined mixed MCC-constrained candidates - seyitkaangunes_28.05.2026-17.05

## Amaç
`ensemble\seyitkaangunes_28.05.2026-16.47` run'ındaki raw/rank/logit panel seçimlerinin kendi transformlarını koruyarak ağırlık çevresinde lokal arama yapmak.

Selection mode: `pooled_mcc_constrained`.
Threshold policy: `best_f1_threshold`.
F1 constraint baseline: `ensemble\seyitkaangunes_28.05.2026-16.47`.
Minimum F1 constraint: `0.903236625859`.
Step/radius: `0.01` / `0.05`.

## Seçilen Panel Adayları
| dataset | source_transform | blend                                                                                                 | f1_best_f1_threshold | mcc_best_f1_threshold | balanced_accuracy_best_f1_threshold | tn_best_f1_threshold | fp_best_f1_threshold | fn_best_f1_threshold | tp_best_f1_threshold |
| ------- | ---------------- | ----------------------------------------------------------------------------------------------------- | -------------------- | --------------------- | ----------------------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | none             | catboost_seed_ensemble:0.35+xgboost:0.10+extratrees:0.43+randomforest:0.12                            | 0.9468               | 0.6825                | 0.7802                              | 12                   | 9                    | 1                    | 89                   |
| kanser  | rank             | catboost_single_panel:0.50+catboost_seed_ensemble:0.04+xgboost:0.06+extratrees:0.22+randomforest:0.18 | 0.9195               | 0.7212                | 0.8378                              | 86                   | 34                   | 11                   | 257                  |
| master  | none             | catboost_single_panel:0.40+xgboost:0.25+extratrees:0.13+randomforest:0.22                             | 0.8951               | 0.5505                | 0.7368                              | 409                  | 373                  | 106                  | 2043                 |
| pah     | rank             | catboost_single_panel:0.13+catboost_seed_ensemble:0.06+xgboost:0.15+extratrees:0.56+randomforest:0.10 | 0.9354               | 0.5316                | 0.7000                              | 26                   | 36                   | 6                    | 304                  |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7537         | 0.7055                  | 0.4254    | 0.8202   | 0.8947          | 0.7852       | 0.6258            | 613 | 372 | 392 | 2425 | 0.7991   | 0.7416            | 0.4801 | 0.8639 | 0.8670    | 0.8608 | 0.6223      |
| best_f1_threshold  | 0.8794         | 0.7637                  | 0.6214    | 0.9242   | 0.8828          | 0.9698       | 0.5576            | 533 | 452 | 124 | 2693 | 0.8485   | 0.7485            | 0.5761 | 0.9034 | 0.8563    | 0.9560 | 0.5411      |
| best_mcc_threshold | 0.8794         | 0.7637                  | 0.6214    | 0.9242   | 0.8828          | 0.9698       | 0.5576            | 533 | 452 | 124 | 2693 | 0.8485   | 0.7485            | 0.5761 | 0.9034 | 0.8563    | 0.9560 | 0.5411      |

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
