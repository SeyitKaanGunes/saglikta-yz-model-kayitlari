# MCC constrained mixed candidate selection - seyitkaangunes_28.05.2026-17.50

## Amaç
F1'i düşürmeden MCC'yi artırmak için tek bir transform/model ailesine bağlı kalmadan panel bazında en iyi adayları seçmek.

Baseline: `ensemble\seyitkaangunes_28.05.2026-17.10`.
Threshold policy: `best_f1_threshold`.
Şart: `macro F1 >= 0.924225289351`.

## Seçilen Panel Adayları
| dataset | source_transform | candidate_source                                                              | blend                                                                                 | f1_best_f1_threshold | mcc_best_f1_threshold | balanced_accuracy_best_f1_threshold | tn_best_f1_threshold | fp_best_f1_threshold | fn_best_f1_threshold | tp_best_f1_threshold |
| ------- | ---------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | -------------------- | --------------------- | ----------------------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | none             | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv        | catboost_seed_ensemble:0.35+xgboost:0.10+extratrees:0.45+randomforest:0.10            | 0.9468               | 0.6825                | 0.7802                              | 12                   | 9                    | 1                    | 89                   |
| kanser  | rank_sqrt        | ensemble\seyitkaangunes_28.05.2026-17.33\all_transformed_blend_candidates.csv | xgboost:0.45+extratrees:0.45+randomforest:0.10                                        | 0.9201               | 0.7215                | 0.8332                              | 84                   | 36                   | 9                    | 259                  |
| master  | rank_sqrt        | ensemble\seyitkaangunes_28.05.2026-17.33\all_transformed_blend_candidates.csv | catboost_single_panel:0.25+catboost_seed_ensemble:0.25+xgboost:0.05+randomforest:0.45 | 0.8944               | 0.5539                | 0.7448                              | 428                  | 354                  | 124                  | 2025                 |
| pah     | rank_square      | ensemble\seyitkaangunes_28.05.2026-17.41\all_transformed_blend_candidates.csv | catboost_single_panel:0.05+randomforest:0.95                                          | 0.9362               | 0.5533                | 0.7274                              | 30                   | 32                   | 9                    | 301                  |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7460         | 0.7058                  | 0.4546    | 0.8035   | 0.8886          | 0.7971       | 0.6146            | 629 | 356 | 440 | 2377 | 0.7906   | 0.7412            | 0.4701 | 0.8566 | 0.8697    | 0.8438 | 0.6386      |
| best_f1_threshold  | 0.8802         | 0.7714                  | 0.6278    | 0.9244   | 0.8853          | 0.9671       | 0.5757            | 554 | 431 | 143 | 2674 | 0.8490   | 0.7558            | 0.5794 | 0.9031 | 0.8612    | 0.9492 | 0.5624      |
| best_mcc_threshold | 0.8802         | 0.7714                  | 0.6278    | 0.9244   | 0.8853          | 0.9671       | 0.5757            | 554 | 431 | 143 | 2674 | 0.8490   | 0.7558            | 0.5794 | 0.9031 | 0.8612    | 0.9492 | 0.5624      |

## Pareto Front Özeti
| dataset | front_size | best_front_f1 | best_front_mcc |
| ------- | ---------- | ------------- | -------------- |
| cftr    | 1          | 0.9468        | 0.6825         |
| kanser  | 4          | 0.9201        | 0.7239         |
| master  | 4          | 0.8953        | 0.5539         |
| pah     | 1          | 0.9362        | 0.5533         |

## Dosyalar
- `selected_panel_blends.csv`: panel bazlı seçilen raw/rank/logit adayları.
- `selected_blend_predictions.csv`: seçilen adayların doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `pooled_summary.csv`: optimize edilen threshold policy için pooled metrik.
- `pareto_front_summary.csv`: panel bazlı Pareto front boyutu.
- `model_params.json`: baseline, aday dosyaları ve F1 kısıtı.

## Not
Bu seçim OOF aday havuzunda yapıldığı için hidden testte model-selection iyimserliği riski vardır; yine de F1'i koruyup MCC'yi artıran en net lokal sinyal budur.
