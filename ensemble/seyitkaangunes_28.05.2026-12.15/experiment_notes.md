# Transformed source F1 blend search - seyitkaangunes_28.05.2026-12.15

## Amaç
Ham base model olasılıkları yerine panel içinde dönüştürülmüş skorları blend ederek calibration farkının F1 üzerindeki etkisini ölçmek.

Transform: `rank`.
Simplex step: `0.05`.
Seçim objective: `best_f1`.

## Panel Bazlı Seçilen Blendler
| dataset | blend                                                                                                 | best_f1_threshold | best_f1 | f1_05  | best_mcc | mcc_05 | balanced_accuracy_best_f1_threshold | balanced_accuracy_05 | fp_best_f1_threshold | fn_best_f1_threshold |
| ------- | ----------------------------------------------------------------------------------------------------- | ----------------- | ------- | ------ | -------- | ------ | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | catboost_single_panel:0.55+catboost_seed_ensemble:0.20+xgboost:0.05+extratrees:0.15+randomforest:0.05 | 0.1581            | 0.9468  | 0.7651 | 0.6825   | 0.4223 | 0.7802                              | 0.7690               | 9                    | 1                    |
| kanser  | catboost_single_panel:0.55+xgboost:0.05+extratrees:0.20+randomforest:0.20                             | 0.2595            | 0.9195  | 0.7826 | 0.7212   | 0.5284 | 0.8378                              | 0.7858               | 34                   | 11                   |
| master  | catboost_single_panel:0.50+catboost_seed_ensemble:0.10+xgboost:0.05+extratrees:0.20+randomforest:0.15 | 0.1874            | 0.8945  | 0.7565 | 0.5417   | 0.4386 | 0.7255                              | 0.7479               | 397                  | 89                   |
| pah     | catboost_single_panel:0.15+catboost_seed_ensemble:0.05+xgboost:0.20+extratrees:0.05+randomforest:0.55 | 0.1054            | 0.9356  | 0.7177 | 0.5298   | 0.3318 | 0.6935                              | 0.7226               | 37                   | 5                    |

## Seçilen Blend Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn   | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | ---- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.6871         | 0.7563                  | 0.4303    | 0.7555   | 0.9462          | 0.6299       | 0.8828            | 850 | 135 | 1026 | 1791 | 0.6946   | 0.7494            | 0.4370 | 0.7552 | 0.9299    | 0.6358 | 0.8629      |
| best_f1_threshold  | 0.8788         | 0.7592                  | 0.6188    | 0.9241   | 0.8804          | 0.9726       | 0.5459            | 508 | 477 | 106  | 2711 | 0.8467   | 0.7391            | 0.5692 | 0.9029 | 0.8504    | 0.9624 | 0.5157      |
| best_mcc_threshold | 0.8788         | 0.7592                  | 0.6188    | 0.9241   | 0.8804          | 0.9726       | 0.5459            | 508 | 477 | 106  | 2711 | 0.8467   | 0.7391            | 0.5692 | 0.9029 | 0.8504    | 0.9624 | 0.5157      |

## En İyi Global Blendler
| blend                                                                                                 | macro_best_f1 | macro_f1_05 | macro_best_mcc | macro_mcc_05 | macro_balanced_accuracy_best_f1 | macro_balanced_accuracy_05 | macro_roc_auc | macro_pr_auc |
| ----------------------------------------------------------------------------------------------------- | ------------- | ----------- | -------------- | ------------ | ------------------------------- | -------------------------- | ------------- | ------------ |
| catboost_single_panel:0.70+xgboost:0.10+extratrees:0.15+randomforest:0.05                             | 0.9218        | 0.7499      | 0.6052         | 0.4007       | 0.7537                          | 0.7368                     | 0.8513        | 0.9439       |
| catboost_single_panel:0.65+xgboost:0.15+extratrees:0.15+randomforest:0.05                             | 0.9215        | 0.7479      | 0.6035         | 0.3975       | 0.7519                          | 0.7350                     | 0.8515        | 0.9438       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.10+xgboost:0.10+extratrees:0.15+randomforest:0.05 | 0.9215        | 0.7482      | 0.6044         | 0.4055       | 0.7533                          | 0.7401                     | 0.8515        | 0.9441       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.05+xgboost:0.15+extratrees:0.15+randomforest:0.05 | 0.9215        | 0.7490      | 0.6035         | 0.4063       | 0.7535                          | 0.7407                     | 0.8522        | 0.9443       |
| catboost_single_panel:0.55+catboost_seed_ensemble:0.15+xgboost:0.15+extratrees:0.10+randomforest:0.05 | 0.9214        | 0.7465      | 0.6027         | 0.4013       | 0.7539                          | 0.7373                     | 0.8509        | 0.9438       |
| catboost_single_panel:0.65+catboost_seed_ensemble:0.05+xgboost:0.10+extratrees:0.15+randomforest:0.05 | 0.9214        | 0.7479      | 0.6044         | 0.3987       | 0.7516                          | 0.7356                     | 0.8513        | 0.9439       |
| catboost_single_panel:0.55+catboost_seed_ensemble:0.10+xgboost:0.15+extratrees:0.15+randomforest:0.05 | 0.9214        | 0.7491      | 0.6036         | 0.4062       | 0.7567                          | 0.7406                     | 0.8524        | 0.9444       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.10+xgboost:0.15+extratrees:0.10+randomforest:0.05 | 0.9214        | 0.7455      | 0.6026         | 0.3949       | 0.7538                          | 0.7333                     | 0.8504        | 0.9435       |
| catboost_single_panel:0.50+catboost_seed_ensemble:0.15+xgboost:0.15+extratrees:0.15+randomforest:0.05 | 0.9214        | 0.7495      | 0.6037         | 0.4095       | 0.7568                          | 0.7428                     | 0.8528        | 0.9446       |
| catboost_single_panel:0.70+xgboost:0.15+extratrees:0.15                                               | 0.9213        | 0.7461      | 0.6026         | 0.3946       | 0.7502                          | 0.7332                     | 0.8495        | 0.9432       |
| catboost_single_panel:0.65+xgboost:0.20+extratrees:0.15                                               | 0.9213        | 0.7462      | 0.6042         | 0.3953       | 0.7571                          | 0.7337                     | 0.8495        | 0.9432       |
| catboost_single_panel:0.55+catboost_seed_ensemble:0.15+xgboost:0.15+extratrees:0.15                   | 0.9210        | 0.7458      | 0.6019         | 0.4001       | 0.7517                          | 0.7366                     | 0.8505        | 0.9438       |

## Dosyalar
- `all_transformed_blend_candidates.csv`: tüm panel/ağırlık adayları.
- `macro_transformed_blend_summary.csv`: aynı ağırlık tüm panellerde kullanılırsa macro sıralama.
- `selected_panel_blends.csv`: panel bazlı seçilen transformed blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF skorları ve label kolonları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `model_params.json`: transform ve grid ayarları.

## Not
Bu skorlar transform sonrası probability gibi yorumlanmamalı; threshold taraması için sıralama/skor olarak kullanılıyor.
