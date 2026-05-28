# Transformed source F1 blend search - seyitkaangunes_28.05.2026-12.17

## Amaç
Ham base model olasılıkları yerine panel içinde dönüştürülmüş skorları blend ederek calibration farkının F1 üzerindeki etkisini ölçmek.

Transform: `logit_z_sigmoid`.
Simplex step: `0.05`.
Seçim objective: `best_f1`.

## Panel Bazlı Seçilen Blendler
| dataset | blend                                                                                                 | best_f1_threshold | best_f1 | f1_05  | best_mcc | mcc_05 | balanced_accuracy_best_f1_threshold | balanced_accuracy_05 | fp_best_f1_threshold | fn_best_f1_threshold |
| ------- | ----------------------------------------------------------------------------------------------------- | ----------------- | ------- | ------ | -------- | ------ | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | catboost_single_panel:0.20+catboost_seed_ensemble:0.50+xgboost:0.05+extratrees:0.25                   | 0.2487            | 0.9468  | 0.8280 | 0.6825   | 0.5020 | 0.7802                              | 0.8135               | 9                    | 1                    |
| kanser  | catboost_single_panel:0.35+catboost_seed_ensemble:0.05+xgboost:0.15+extratrees:0.30+randomforest:0.15 | 0.3396            | 0.9192  | 0.8118 | 0.7212   | 0.5630 | 0.8401                              | 0.8040               | 33                   | 12                   |
| master  | catboost_single_panel:0.50+xgboost:0.25+extratrees:0.05+randomforest:0.20                             | 0.2999            | 0.8945  | 0.8049 | 0.5479   | 0.4823 | 0.7300                              | 0.7697               | 387                  | 97                   |
| pah     | catboost_single_panel:0.35+xgboost:0.10+extratrees:0.05+randomforest:0.50                             | 0.2253            | 0.9342  | 0.6817 | 0.5157   | 0.2672 | 0.6855                              | 0.6790               | 38                   | 5                    |

## Seçilen Blend Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7140         | 0.7666                  | 0.4536    | 0.7816   | 0.9405          | 0.6728       | 0.8603            | 820 | 165 | 853 | 1964 | 0.7322   | 0.7648            | 0.4675 | 0.7942 | 0.9225    | 0.6972 | 0.8325      |
| best_f1_threshold  | 0.8783         | 0.7589                  | 0.6159    | 0.9237   | 0.8811          | 0.9707       | 0.5472            | 518 | 467 | 115 | 2702 | 0.8469   | 0.7425            | 0.5705 | 0.9028 | 0.8526    | 0.9592 | 0.5259      |
| best_mcc_threshold | 0.8782         | 0.7624                  | 0.6168    | 0.9232   | 0.8836          | 0.9665       | 0.5583            | 553 | 432 | 151 | 2666 | 0.8467   | 0.7539            | 0.5728 | 0.9014 | 0.8606    | 0.9464 | 0.5614      |

## En İyi Global Blendler
| blend                                                                                                 | macro_best_f1 | macro_f1_05 | macro_best_mcc | macro_mcc_05 | macro_balanced_accuracy_best_f1 | macro_balanced_accuracy_05 | macro_roc_auc | macro_pr_auc |
| ----------------------------------------------------------------------------------------------------- | ------------- | ----------- | -------------- | ------------ | ------------------------------- | -------------------------- | ------------- | ------------ |
| catboost_single_panel:0.50+catboost_seed_ensemble:0.15+xgboost:0.10+extratrees:0.20+randomforest:0.05 | 0.9219        | 0.7907      | 0.6061         | 0.4441       | 0.7546                          | 0.7603                     | 0.8552        | 0.9457       |
| catboost_single_panel:0.55+catboost_seed_ensemble:0.10+xgboost:0.15+extratrees:0.20                   | 0.9216        | 0.7943      | 0.6031         | 0.4490       | 0.7549                          | 0.7628                     | 0.8529        | 0.9449       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.05+xgboost:0.15+extratrees:0.20                   | 0.9215        | 0.7941      | 0.6026         | 0.4486       | 0.7530                          | 0.7627                     | 0.8523        | 0.9446       |
| catboost_single_panel:0.45+catboost_seed_ensemble:0.20+xgboost:0.10+extratrees:0.20+randomforest:0.05 | 0.9215        | 0.7918      | 0.6030         | 0.4556       | 0.7525                          | 0.7679                     | 0.8549        | 0.9456       |
| catboost_single_panel:0.55+catboost_seed_ensemble:0.10+xgboost:0.15+extratrees:0.15+randomforest:0.05 | 0.9215        | 0.7900      | 0.6033         | 0.4428       | 0.7545                          | 0.7597                     | 0.8536        | 0.9450       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.05+xgboost:0.15+extratrees:0.15+randomforest:0.05 | 0.9215        | 0.7914      | 0.6028         | 0.4446       | 0.7535                          | 0.7606                     | 0.8532        | 0.9448       |
| catboost_single_panel:0.50+catboost_seed_ensemble:0.15+xgboost:0.15+extratrees:0.15+randomforest:0.05 | 0.9215        | 0.7901      | 0.6031         | 0.4431       | 0.7547                          | 0.7597                     | 0.8539        | 0.9451       |
| catboost_single_panel:0.65+xgboost:0.15+extratrees:0.15+randomforest:0.05                             | 0.9215        | 0.7937      | 0.6027         | 0.4478       | 0.7536                          | 0.7622                     | 0.8531        | 0.9447       |
| catboost_single_panel:0.50+catboost_seed_ensemble:0.10+xgboost:0.15+extratrees:0.20+randomforest:0.05 | 0.9214        | 0.7905      | 0.6031         | 0.4447       | 0.7525                          | 0.7606                     | 0.8550        | 0.9456       |
| catboost_single_panel:0.50+catboost_seed_ensemble:0.15+xgboost:0.15+extratrees:0.20                   | 0.9214        | 0.7914      | 0.6028         | 0.4448       | 0.7545                          | 0.7606                     | 0.8534        | 0.9451       |
| catboost_single_panel:0.45+catboost_seed_ensemble:0.20+xgboost:0.15+extratrees:0.20                   | 0.9214        | 0.7913      | 0.6029         | 0.4441       | 0.7541                          | 0.7603                     | 0.8534        | 0.9451       |
| catboost_single_panel:0.40+catboost_seed_ensemble:0.25+xgboost:0.15+extratrees:0.20                   | 0.9214        | 0.7898      | 0.6029         | 0.4523       | 0.7544                          | 0.7661                     | 0.8532        | 0.9451       |

## Dosyalar
- `all_transformed_blend_candidates.csv`: tüm panel/ağırlık adayları.
- `macro_transformed_blend_summary.csv`: aynı ağırlık tüm panellerde kullanılırsa macro sıralama.
- `selected_panel_blends.csv`: panel bazlı seçilen transformed blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF skorları ve label kolonları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `model_params.json`: transform ve grid ayarları.

## Not
Bu skorlar transform sonrası probability gibi yorumlanmamalı; threshold taraması için sıralama/skor olarak kullanılıyor.
