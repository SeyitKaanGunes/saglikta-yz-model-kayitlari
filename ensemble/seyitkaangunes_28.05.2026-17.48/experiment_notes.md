# Pooled MCC constrained mixed candidate selection - seyitkaangunes_28.05.2026-17.48

## Amaç
Pooled/global F1'i düşürmeden pooled MCC'yi artırmak. Bu, şartnamedeki F1 tek TP/FP/FN toplamı olarak hesaplanıyorsa daha doğru optimizasyon çizgisidir.

Baseline: `ensemble\seyitkaangunes_28.05.2026-17.10`.
Threshold policy: `best_f1_threshold`.
Şart: `pooled F1 >= 0.903485254692`.
Shortlist: her panel için F1 ve MCC sıralamalarından ilk `24` aday.

## Seçilen Panel Adayları
| dataset | source_transform | candidate_source                                                              | blend                                                                               | f1_best_f1_threshold | mcc_best_f1_threshold | balanced_accuracy_best_f1_threshold | tn_best_f1_threshold | fp_best_f1_threshold | fn_best_f1_threshold | tp_best_f1_threshold |
| ------- | ---------------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | -------------------- | --------------------- | ----------------------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | none             | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv        | catboost_seed_ensemble:0.35+xgboost:0.10+extratrees:0.45+randomforest:0.10          | 0.9468               | 0.6825                | 0.7802                              | 12                   | 9                    | 1                    | 89                   |
| kanser  | none             | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv        | catboost_single_panel:0.40+extratrees:0.20+randomforest:0.40                        | 0.9189               | 0.7213                | 0.8424                              | 88                   | 32                   | 13                   | 255                  |
| master  | none             | ensemble\seyitkaangunes_28.05.2026-12.00\all_local_refine_candidates.csv      | catboost_single_panel:0.42+catboost_seed_ensemble:0.13+xgboost:0.21+extratrees:0.24 | 0.8953               | 0.5459                | 0.7276                              | 388                  | 394                  | 88                   | 2061                 |
| pah     | rank_square      | ensemble\seyitkaangunes_28.05.2026-17.41\all_transformed_blend_candidates.csv | catboost_single_panel:0.05+randomforest:0.95                                        | 0.9362               | 0.5533                | 0.7274                              | 30                   | 32                   | 9                    | 301                  |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7469         | 0.7047                  | 0.4539    | 0.8044   | 0.8886          | 0.7990       | 0.6103            | 588 | 397 | 381 | 2436 | 0.7954   | 0.7309            | 0.4642 | 0.8623 | 0.8599    | 0.8647 | 0.5970      |
| best_f1_threshold  | 0.8798         | 0.7694                  | 0.6258    | 0.9243   | 0.8850          | 0.9676       | 0.5712            | 518 | 467 | 111 | 2706 | 0.8480   | 0.7432            | 0.5736 | 0.9035 | 0.8528    | 0.9606 | 0.5259      |
| best_mcc_threshold | 0.8798         | 0.7694                  | 0.6258    | 0.9243   | 0.8850          | 0.9676       | 0.5712            | 518 | 467 | 111 | 2706 | 0.8480   | 0.7432            | 0.5736 | 0.9035 | 0.8528    | 0.9606 | 0.5259      |

## Shortlist Özeti
| dataset | deduped_candidate_count | shortlist_count | best_shortlist_f1 | best_shortlist_mcc |
| ------- | ----------------------- | --------------- | ----------------- | ------------------ |
| cftr    | 41                      | 28              | 0.9468            | 0.6825             |
| kanser  | 98                      | 30              | 0.9201            | 0.7239             |
| master  | 6659                    | 48              | 0.8953            | 0.5539             |
| pah     | 116                     | 30              | 0.9362            | 0.5533             |

## Dosyalar
- `selected_panel_blends.csv`: panel bazlı seçilen raw/rank/logit adayları.
- `selected_blend_predictions.csv`: seçilen adayların doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `pooled_summary.csv`: optimize edilen pooled metrik.
- `candidate_shortlist_summary.csv`: panel bazlı shortlist boyutu.
- `model_params.json`: baseline, aday dosyaları ve F1 kısıtı.

## Not
Macro F1 değil, pooled F1 korunur. Resmi hesap macro ise `16.33` daha iyi; resmi hesap pooled ise bu koşu daha güçlü MCC/F1 dengesi verir.
