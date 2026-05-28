# Transformed source F1 blend search - seyitkaangunes_28.05.2026-17.41

## Amaç
Ham base model olasılıkları yerine panel içinde dönüştürülmüş skorları blend ederek calibration farkının F1 üzerindeki etkisini ölçmek.

Transform: `rank_square`.
Simplex step: `0.05`.
Seçim objective: `best_f1`.

## Panel Bazlı Seçilen Blendler
| dataset | blend                                                                                                 | best_f1_threshold | best_f1 | f1_05  | best_mcc | mcc_05 | balanced_accuracy_best_f1_threshold | balanced_accuracy_05 | fp_best_f1_threshold | fn_best_f1_threshold |
| ------- | ----------------------------------------------------------------------------------------------------- | ----------------- | ------- | ------ | -------- | ------ | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | catboost_single_panel:0.60+catboost_seed_ensemble:0.15+xgboost:0.05+randomforest:0.20                 | 0.0246            | 0.9418  | 0.5600 | 0.6467   | 0.3278 | 0.7563                              | 0.6944               | 10                   | 1                    |
| kanser  | catboost_single_panel:0.05+catboost_seed_ensemble:0.25+extratrees:0.45+randomforest:0.25              | 0.0741            | 0.9176  | 0.5907 | 0.7147   | 0.3939 | 0.8359                              | 0.6960               | 34                   | 12                   |
| master  | catboost_single_panel:0.70+catboost_seed_ensemble:0.05+xgboost:0.15+extratrees:0.05+randomforest:0.05 | 0.0340            | 0.8933  | 0.5322 | 0.5365   | 0.3008 | 0.7239                              | 0.6541               | 398                  | 93                   |
| pah     | catboost_single_panel:0.05+randomforest:0.95                                                          | 0.0148            | 0.9362  | 0.5095 | 0.5533   | 0.2424 | 0.7274                              | 0.6484               | 32                   | 9                    |

## Seçilen Blend Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn   | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | ---- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.5164         | 0.6732                  | 0.3162    | 0.5481   | 0.9702          | 0.3826       | 0.9639            | 929 | 56  | 1764 | 1053 | 0.5213   | 0.6585            | 0.3055 | 0.5364 | 0.9495    | 0.3738 | 0.9431      |
| best_f1_threshold  | 0.8762         | 0.7609                  | 0.6128    | 0.9222   | 0.8809          | 0.9680       | 0.5538            | 511 | 474 | 115  | 2702 | 0.8451   | 0.7390            | 0.5646 | 0.9017 | 0.8508    | 0.9592 | 0.5188      |
| best_mcc_threshold | 0.8762         | 0.7609                  | 0.6128    | 0.9222   | 0.8809          | 0.9680       | 0.5538            | 511 | 474 | 115  | 2702 | 0.8451   | 0.7390            | 0.5646 | 0.9017 | 0.8508    | 0.9592 | 0.5188      |

## En İyi Global Blendler
| blend                                                                                 | macro_best_f1 | macro_f1_05 | macro_best_mcc | macro_mcc_05 | macro_balanced_accuracy_best_f1 | macro_balanced_accuracy_05 | macro_roc_auc | macro_pr_auc |
| ------------------------------------------------------------------------------------- | ------------- | ----------- | -------------- | ------------ | ------------------------------- | -------------------------- | ------------- | ------------ |
| catboost_single_panel:0.70+xgboost:0.10+randomforest:0.20                             | 0.9202        | 0.5310      | 0.5991         | 0.2997       | 0.7528                          | 0.6616                     | 0.8515        | 0.9432       |
| catboost_single_panel:0.65+catboost_seed_ensemble:0.05+xgboost:0.10+randomforest:0.20 | 0.9198        | 0.5320      | 0.5959         | 0.3005       | 0.7524                          | 0.6621                     | 0.8519        | 0.9434       |
| catboost_single_panel:0.65+catboost_seed_ensemble:0.10+xgboost:0.05+randomforest:0.20 | 0.9195        | 0.5377      | 0.5927         | 0.3034       | 0.7451                          | 0.6646                     | 0.8515        | 0.9433       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.10+xgboost:0.10+randomforest:0.20 | 0.9195        | 0.5330      | 0.5930         | 0.3036       | 0.7487                          | 0.6635                     | 0.8516        | 0.9435       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.15+xgboost:0.05+randomforest:0.20 | 0.9194        | 0.5420      | 0.5926         | 0.3082       | 0.7411                          | 0.6676                     | 0.8517        | 0.9435       |
| catboost_single_panel:0.65+xgboost:0.10+randomforest:0.25                             | 0.9194        | 0.5293      | 0.5907         | 0.2989       | 0.7441                          | 0.6609                     | 0.8525        | 0.9436       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.20+xgboost:0.05+extratrees:0.15   | 0.9192        | 0.5323      | 0.5895         | 0.3000       | 0.7448                          | 0.6621                     | 0.8469        | 0.9425       |
| catboost_single_panel:0.70+xgboost:0.10+extratrees:0.05+randomforest:0.15             | 0.9191        | 0.5331      | 0.5878         | 0.2984       | 0.7429                          | 0.6615                     | 0.8509        | 0.9432       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.05+xgboost:0.05+randomforest:0.30 | 0.9190        | 0.5294      | 0.5909         | 0.2986       | 0.7475                          | 0.6608                     | 0.8540        | 0.9441       |
| catboost_single_panel:0.55+catboost_seed_ensemble:0.10+xgboost:0.10+randomforest:0.25 | 0.9190        | 0.5287      | 0.5908         | 0.3008       | 0.7470                          | 0.6616                     | 0.8531        | 0.9440       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.05+xgboost:0.10+randomforest:0.25 | 0.9190        | 0.5305      | 0.5909         | 0.3017       | 0.7462                          | 0.6623                     | 0.8530        | 0.9438       |
| catboost_single_panel:0.65+xgboost:0.05+randomforest:0.30                             | 0.9189        | 0.5294      | 0.5907         | 0.2964       | 0.7475                          | 0.6599                     | 0.8534        | 0.9438       |

## Dosyalar
- `all_transformed_blend_candidates.csv`: tüm panel/ağırlık adayları.
- `macro_transformed_blend_summary.csv`: aynı ağırlık tüm panellerde kullanılırsa macro sıralama.
- `selected_panel_blends.csv`: panel bazlı seçilen transformed blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF skorları ve label kolonları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `model_params.json`: transform ve grid ayarları.

## Not
Bu skorlar transform sonrası probability gibi yorumlanmamalı; threshold taraması için sıralama/skor olarak kullanılıyor.
