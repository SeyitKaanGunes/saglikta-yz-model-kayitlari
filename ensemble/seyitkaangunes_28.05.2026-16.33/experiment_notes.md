# MCC constrained mixed candidate selection - seyitkaangunes_28.05.2026-16.33

## Amaç
F1'i düşürmeden MCC'yi artırmak için tek bir transform/model ailesine bağlı kalmadan panel bazında en iyi adayları seçmek.

Baseline: `ensemble\seyitkaangunes_28.05.2026-12.20`.
Threshold policy: `best_f1_threshold`.
Şart: `macro F1 >= 0.924191115215`.

## Seçilen Panel Adayları
| dataset | source_transform | candidate_source                                                              | blend                                                                               | f1_best_f1_threshold | mcc_best_f1_threshold | balanced_accuracy_best_f1_threshold | tn_best_f1_threshold | fp_best_f1_threshold | fn_best_f1_threshold | tp_best_f1_threshold |
| ------- | ---------------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | -------------------- | --------------------- | ----------------------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | none             | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv        | catboost_seed_ensemble:0.35+xgboost:0.10+extratrees:0.45+randomforest:0.10          | 0.9468               | 0.6825                | 0.7802                              | 12                   | 9                    | 1                    | 89                   |
| kanser  | rank             | ensemble\seyitkaangunes_28.05.2026-12.15\all_transformed_blend_candidates.csv | catboost_single_panel:0.55+xgboost:0.05+extratrees:0.20+randomforest:0.20           | 0.9195               | 0.7212                | 0.8378                              | 86                   | 34                   | 11                   | 257                  |
| master  | none             | ensemble\seyitkaangunes_28.05.2026-12.00\all_local_refine_candidates.csv      | catboost_single_panel:0.42+catboost_seed_ensemble:0.13+xgboost:0.21+extratrees:0.24 | 0.8953               | 0.5459                | 0.7276                              | 388                  | 394                  | 88                   | 2061                 |
| pah     | rank             | ensemble\seyitkaangunes_28.05.2026-12.15\all_transformed_blend_candidates.csv | catboost_seed_ensemble:0.30+randomforest:0.70                                       | 0.9352               | 0.5340                | 0.7065                              | 27                   | 35                   | 7                    | 303                  |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7558         | 0.7071                  | 0.4283    | 0.8223   | 0.8951          | 0.7885       | 0.6257            | 601 | 384 | 383 | 2434 | 0.7983   | 0.7371            | 0.4743 | 0.8639 | 0.8637    | 0.8640 | 0.6102      |
| best_f1_threshold  | 0.8791         | 0.7630                  | 0.6209    | 0.9242   | 0.8818          | 0.9711       | 0.5549            | 513 | 472 | 107 | 2710 | 0.8477   | 0.7414            | 0.5726 | 0.9035 | 0.8517    | 0.9620 | 0.5208      |
| best_mcc_threshold | 0.8791         | 0.7630                  | 0.6209    | 0.9242   | 0.8818          | 0.9711       | 0.5549            | 513 | 472 | 107 | 2710 | 0.8477   | 0.7414            | 0.5726 | 0.9035 | 0.8517    | 0.9620 | 0.5208      |

## Pareto Front Özeti
| dataset | front_size | best_front_f1 | best_front_mcc |
| ------- | ---------- | ------------- | -------------- |
| cftr    | 1          | 0.9468        | 0.6825         |
| kanser  | 6          | 0.9195        | 0.7239         |
| master  | 3          | 0.8953        | 0.5528         |
| pah     | 3          | 0.9356        | 0.5340         |

## Dosyalar
- `selected_panel_blends.csv`: panel bazlı seçilen raw/rank/logit adayları.
- `selected_blend_predictions.csv`: seçilen adayların doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `pooled_summary.csv`: optimize edilen threshold policy için pooled metrik.
- `pareto_front_summary.csv`: panel bazlı Pareto front boyutu.
- `model_params.json`: baseline, aday dosyaları ve F1 kısıtı.

## Not
Bu seçim OOF aday havuzunda yapıldığı için hidden testte model-selection iyimserliği riski vardır; yine de F1'i koruyup MCC'yi artıran en net lokal sinyal budur.
