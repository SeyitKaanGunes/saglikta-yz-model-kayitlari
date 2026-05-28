# Local refined F1 blend search - seyitkaangunes_28.05.2026-12.05

## Amaç
`ensemble\seyitkaangunes_28.05.2026-12.00` run'ında bulunan fine-grid ağırlıkların çevresinde lokal arama yapmak.

Bu koşu yeni model eğitmez; aynı OOF kaynakları kullanılır. Her panelde seçili ağırlıkların `0.02` çevresinde `0.01` adımlı simplex araması yapılır.

Seçim objective: `best_f1`.

## Panel Bazlı Seçilen Blendler
| dataset | blend                                                                                                      | best_f1_threshold | best_f1 | f1_05  | best_mcc | mcc_05 | balanced_accuracy_best_f1_threshold | balanced_accuracy_05 | fp_best_f1_threshold | fn_best_f1_threshold |
| ------- | ---------------------------------------------------------------------------------------------------------- | ----------------- | ------- | ------ | -------- | ------ | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | catboost_single_panel:0.110+catboost_seed_ensemble:0.300+xgboost:0.135+extratrees:0.260+randomforest:0.195 | 0.5646            | 0.9468  | 0.9223 | 0.6825   | 0.4880 | 0.7802                              | 0.6611               | 9                    | 1                    |
| kanser  | catboost_single_panel:0.250+xgboost:0.155+extratrees:0.305+randomforest:0.290                              | 0.4502            | 0.9192  | 0.9147 | 0.7212   | 0.7095 | 0.8401                              | 0.8410               | 33                   | 12                   |
| master  | catboost_single_panel:0.420+catboost_seed_ensemble:0.130+xgboost:0.210+extratrees:0.240                    | 0.4218            | 0.8953  | 0.8872 | 0.5459   | 0.5309 | 0.7276                              | 0.7415               | 394                  | 88                   |
| pah     | catboost_single_panel:0.060+catboost_seed_ensemble:0.040+xgboost:0.115+extratrees:0.675+randomforest:0.110 | 0.5382            | 0.9319  | 0.9250 | 0.5123   | 0.4350 | 0.7032                              | 0.6565               | 35                   | 9                    |

## Seçilen Blend Özetleri
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8598         | 0.7250                  | 0.5408    | 0.9123   | 0.8717          | 0.9572       | 0.4928            | 553 | 432 | 185 | 2632 | 0.8377   | 0.7479            | 0.5492 | 0.8951 | 0.8590    | 0.9343 | 0.5614      |
| best_f1_threshold  | 0.8778         | 0.7628                  | 0.6155    | 0.9233   | 0.8823          | 0.9685       | 0.5570            | 514 | 471 | 110 | 2707 | 0.8472   | 0.7414            | 0.5711 | 0.9031 | 0.8518    | 0.9610 | 0.5218      |
| best_mcc_threshold | 0.8778         | 0.7628                  | 0.6155    | 0.9233   | 0.8823          | 0.9685       | 0.5570            | 514 | 471 | 110 | 2707 | 0.8472   | 0.7414            | 0.5711 | 0.9031 | 0.8518    | 0.9610 | 0.5218      |

## Dosyalar
- `all_local_refine_candidates.csv`: lokal arama adayları.
- `selected_panel_blends.csv`: panel bazlı seçilen lokal-refine blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve label kolonları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `model_params.json`: kaynak run, radius, step ve aday sayıları.
