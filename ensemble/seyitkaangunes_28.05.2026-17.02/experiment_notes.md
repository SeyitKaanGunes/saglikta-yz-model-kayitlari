# Local refined mixed MCC-constrained candidates - seyitkaangunes_28.05.2026-17.02

## Amaç
`ensemble\seyitkaangunes_28.05.2026-16.33` run'ındaki raw/rank/logit panel seçimlerinin kendi transformlarını koruyarak ağırlık çevresinde lokal arama yapmak.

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
| master  | none             | catboost_single_panel:0.42+catboost_seed_ensemble:0.13+xgboost:0.21+extratrees:0.24                   | 0.8953               | 0.5459                | 0.7276                              | 388                  | 394                  | 88                   | 2061                 |
| pah     | rank             | catboost_seed_ensemble:0.26+extratrees:0.03+randomforest:0.71                                         | 0.9352               | 0.5340                | 0.7065                              | 27                   | 35                   | 7                    | 303                  |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7551         | 0.7050                  | 0.4250    | 0.8219   | 0.8938          | 0.7883       | 0.6217            | 600 | 385 | 383 | 2434 | 0.7980   | 0.7366            | 0.4735 | 0.8637 | 0.8634    | 0.8640 | 0.6091      |
| best_f1_threshold  | 0.8791         | 0.7630                  | 0.6209    | 0.9242   | 0.8818          | 0.9711       | 0.5549            | 513 | 472 | 107 | 2710 | 0.8477   | 0.7414            | 0.5726 | 0.9035 | 0.8517    | 0.9620 | 0.5208      |
| best_mcc_threshold | 0.8791         | 0.7630                  | 0.6209    | 0.9242   | 0.8818          | 0.9711       | 0.5549            | 513 | 472 | 107 | 2710 | 0.8477   | 0.7414            | 0.5726 | 0.9035 | 0.8517    | 0.9620 | 0.5208      |

## Frontier/Shortlist Özeti
| dataset | deduped_candidate_count | shortlist_count | best_shortlist_f1 | best_shortlist_mcc |
| ------- | ----------------------- | --------------- | ----------------- | ------------------ |
| cftr    | 5                       | 5               | 0.9468            | 0.6825             |
| kanser  | 14                      | 14              | 0.9195            | 0.7212             |
| master  | 149                     | 48              | 0.8953            | 0.5459             |
| pah     | 4                       | 4               | 0.9352            | 0.5340             |

## Dosyalar
- `all_local_mixed_candidates.csv`: lokal arama adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: kaynak run, kısıt ve local grid.
