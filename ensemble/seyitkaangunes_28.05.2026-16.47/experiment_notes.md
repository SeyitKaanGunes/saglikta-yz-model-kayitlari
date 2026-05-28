# Pooled MCC constrained mixed candidate selection - seyitkaangunes_28.05.2026-16.47

## Amaç
Pooled/global F1'i düşürmeden pooled MCC'yi artırmak. Bu, şartnamedeki F1 tek TP/FP/FN toplamı olarak hesaplanıyorsa daha doğru optimizasyon çizgisidir.

Baseline: `ensemble\seyitkaangunes_28.05.2026-12.20`.
Threshold policy: `best_f1_threshold`.
Şart: `pooled F1 >= 0.903215059137`.
Shortlist: her panel için F1 ve MCC sıralamalarından ilk `24` aday.

## Seçilen Panel Adayları
| dataset | source_transform | candidate_source                                                              | blend                                                                                                 | f1_best_f1_threshold | mcc_best_f1_threshold | balanced_accuracy_best_f1_threshold | tn_best_f1_threshold | fp_best_f1_threshold | fn_best_f1_threshold | tp_best_f1_threshold |
| ------- | ---------------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | -------------------- | --------------------- | ----------------------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | none             | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv        | catboost_seed_ensemble:0.35+xgboost:0.10+extratrees:0.45+randomforest:0.10                            | 0.9468               | 0.6825                | 0.7802                              | 12                   | 9                    | 1                    | 89                   |
| kanser  | rank             | ensemble\seyitkaangunes_28.05.2026-12.15\all_transformed_blend_candidates.csv | catboost_single_panel:0.55+xgboost:0.05+extratrees:0.20+randomforest:0.20                             | 0.9195               | 0.7212                | 0.8378                              | 86                   | 34                   | 11                   | 257                  |
| master  | none             | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv        | catboost_single_panel:0.40+xgboost:0.25+extratrees:0.10+randomforest:0.25                             | 0.8949               | 0.5494                | 0.7362                              | 408                  | 374                  | 106                  | 2043                 |
| pah     | rank             | ensemble\seyitkaangunes_28.05.2026-12.15\all_transformed_blend_candidates.csv | catboost_single_panel:0.15+catboost_seed_ensemble:0.05+xgboost:0.15+extratrees:0.55+randomforest:0.10 | 0.9354               | 0.5316                | 0.7000                              | 26                   | 36                   | 6                    | 304                  |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7536         | 0.7054                  | 0.4254    | 0.8202   | 0.8946          | 0.7853       | 0.6255            | 612 | 373 | 392 | 2425 | 0.7988   | 0.7411            | 0.4792 | 0.8638 | 0.8667    | 0.8608 | 0.6213      |
| best_f1_threshold  | 0.8793         | 0.7635                  | 0.6212    | 0.9241   | 0.8827          | 0.9698       | 0.5573            | 532 | 453 | 124 | 2693 | 0.8482   | 0.7480            | 0.5752 | 0.9032 | 0.8560    | 0.9560 | 0.5401      |
| best_mcc_threshold | 0.8793         | 0.7635                  | 0.6212    | 0.9241   | 0.8827          | 0.9698       | 0.5573            | 532 | 453 | 124 | 2693 | 0.8482   | 0.7480            | 0.5752 | 0.9032 | 0.8560    | 0.9560 | 0.5401      |

## Shortlist Özeti
| dataset | deduped_candidate_count | shortlist_count | best_shortlist_f1 | best_shortlist_mcc |
| ------- | ----------------------- | --------------- | ----------------- | ------------------ |
| cftr    | 39                      | 28              | 0.9468            | 0.6825             |
| kanser  | 91                      | 31              | 0.9195            | 0.7239             |
| master  | 5008                    | 47              | 0.8953            | 0.5528             |
| pah     | 108                     | 31              | 0.9356            | 0.5340             |

## Dosyalar
- `selected_panel_blends.csv`: panel bazlı seçilen raw/rank/logit adayları.
- `selected_blend_predictions.csv`: seçilen adayların doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `pooled_summary.csv`: optimize edilen pooled metrik.
- `candidate_shortlist_summary.csv`: panel bazlı shortlist boyutu.
- `model_params.json`: baseline, aday dosyaları ve F1 kısıtı.

## Not
Macro F1 değil, pooled F1 korunur. Resmi hesap macro ise `16.33` daha iyi; resmi hesap pooled ise bu koşu daha güçlü MCC/F1 dengesi verir.
