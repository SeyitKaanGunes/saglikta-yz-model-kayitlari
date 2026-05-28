# Local refined F1 blend search - seyitkaangunes_28.05.2026-12.23

## Amaç
`ensemble\seyitkaangunes_28.05.2026-12.20` run'ında bulunan fine-grid ağırlıkların çevresinde lokal arama yapmak.

Bu koşu yeni model eğitmez; aynı OOF kaynakları kullanılır. Her panelde seçili ağırlıkların `0.02` çevresinde `0.01` adımlı simplex araması yapılır.

Seçim objective: `best_f1`.
Source transform: `rank`.

## Panel Bazlı Seçilen Blendler
| dataset | blend                                                                                                      | best_f1_threshold | best_f1 | f1_05  | best_mcc | mcc_05 | balanced_accuracy_best_f1_threshold | balanced_accuracy_05 | fp_best_f1_threshold | fn_best_f1_threshold |
| ------- | ---------------------------------------------------------------------------------------------------------- | ----------------- | ------- | ------ | -------- | ------ | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | catboost_single_panel:0.480+catboost_seed_ensemble:0.180+xgboost:0.120+extratrees:0.145+randomforest:0.075 | 0.1562            | 0.9468  | 0.7651 | 0.6825   | 0.4223 | 0.7802                              | 0.7690               | 9                    | 1                    |
| kanser  | catboost_single_panel:0.515+catboost_seed_ensemble:0.030+xgboost:0.050+extratrees:0.205+randomforest:0.200 | 0.2595            | 0.9195  | 0.7852 | 0.7212   | 0.5319 | 0.8378                              | 0.7877               | 34                   | 11                   |
| master  | catboost_single_panel:0.530+catboost_seed_ensemble:0.070+xgboost:0.060+extratrees:0.190+randomforest:0.150 | 0.1877            | 0.8949  | 0.7572 | 0.5438   | 0.4413 | 0.7267                              | 0.7494               | 395                  | 89                   |
| pah     | catboost_single_panel:0.135+catboost_seed_ensemble:0.095+xgboost:0.170+extratrees:0.045+randomforest:0.555 | 0.1035            | 0.9356  | 0.7203 | 0.5298   | 0.3342 | 0.6935                              | 0.7242               | 37                   | 5                    |

## Seçilen Blend Özetleri
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn   | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | ---- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.6887         | 0.7576                  | 0.4324    | 0.7570   | 0.9466          | 0.6317       | 0.8834            | 852 | 133 | 1023 | 1794 | 0.6959   | 0.7509            | 0.4398 | 0.7563 | 0.9310    | 0.6368 | 0.8650      |
| best_f1_threshold  | 0.8790         | 0.7596                  | 0.6193    | 0.9242   | 0.8806          | 0.9726       | 0.5466            | 510 | 475 | 106  | 2711 | 0.8472   | 0.7401            | 0.5709 | 0.9032 | 0.8509    | 0.9624 | 0.5178      |
| best_mcc_threshold | 0.8790         | 0.7596                  | 0.6193    | 0.9242   | 0.8806          | 0.9726       | 0.5466            | 510 | 475 | 106  | 2711 | 0.8472   | 0.7401            | 0.5709 | 0.9032 | 0.8509    | 0.9624 | 0.5178      |

## Dosyalar
- `all_local_refine_candidates.csv`: lokal arama adayları.
- `selected_panel_blends.csv`: panel bazlı seçilen lokal-refine blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve label kolonları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `model_params.json`: kaynak run, radius, step ve aday sayıları.
