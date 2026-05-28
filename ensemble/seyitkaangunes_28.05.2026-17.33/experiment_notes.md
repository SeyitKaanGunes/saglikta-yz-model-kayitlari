# Transformed source F1 blend search - seyitkaangunes_28.05.2026-17.33

## Amaç
Ham base model olasılıkları yerine panel içinde dönüştürülmüş skorları blend ederek calibration farkının F1 üzerindeki etkisini ölçmek.

Transform: `rank_sqrt`.
Simplex step: `0.05`.
Seçim objective: `best_f1`.

## Panel Bazlı Seçilen Blendler
| dataset | blend                                                                                                 | best_f1_threshold | best_f1 | f1_05  | best_mcc | mcc_05 | balanced_accuracy_best_f1_threshold | balanced_accuracy_05 | fp_best_f1_threshold | fn_best_f1_threshold |
| ------- | ----------------------------------------------------------------------------------------------------- | ----------------- | ------- | ------ | -------- | ------ | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | catboost_single_panel:0.50+catboost_seed_ensemble:0.15+xgboost:0.10+extratrees:0.20+randomforest:0.05 | 0.3884            | 0.9468  | 0.9040 | 0.6825   | 0.5286 | 0.7802                              | 0.7778               | 9                    | 1                    |
| kanser  | catboost_seed_ensemble:0.20+xgboost:0.35+extratrees:0.45                                              | 0.4989            | 0.9201  | 0.9181 | 0.7215   | 0.7149 | 0.8332                              | 0.8313               | 36                   | 9                    |
| master  | catboost_single_panel:0.65+extratrees:0.15+randomforest:0.20                                          | 0.4218            | 0.8952  | 0.8827 | 0.5447   | 0.5332 | 0.7262                              | 0.7547               | 397                  | 86                   |
| pah     | catboost_single_panel:0.25+catboost_seed_ensemble:0.10+xgboost:0.15+randomforest:0.50                 | 0.3176            | 0.9354  | 0.8605 | 0.5316   | 0.3153 | 0.7000                              | 0.6790               | 36                   | 6                    |

## Seçilen Blend Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8323         | 0.7607                  | 0.5230    | 0.8913   | 0.8896          | 0.8951       | 0.6263            | 605 | 380 | 282 | 2535 | 0.8259   | 0.7571            | 0.5326 | 0.8845 | 0.8696    | 0.8999 | 0.6142      |
| best_f1_threshold  | 0.8791         | 0.7599                  | 0.6201    | 0.9244   | 0.8797          | 0.9740       | 0.5458            | 507 | 478 | 102 | 2715 | 0.8474   | 0.7393            | 0.5716 | 0.9035 | 0.8503    | 0.9638 | 0.5147      |
| best_mcc_threshold | 0.8791         | 0.7599                  | 0.6201    | 0.9244   | 0.8797          | 0.9740       | 0.5458            | 507 | 478 | 102 | 2715 | 0.8474   | 0.7393            | 0.5716 | 0.9035 | 0.8503    | 0.9638 | 0.5147      |

## En İyi Global Blendler
| blend                                                                                                 | macro_best_f1 | macro_f1_05 | macro_best_mcc | macro_mcc_05 | macro_balanced_accuracy_best_f1 | macro_balanced_accuracy_05 | macro_roc_auc | macro_pr_auc |
| ----------------------------------------------------------------------------------------------------- | ------------- | ----------- | -------------- | ------------ | ------------------------------- | -------------------------- | ------------- | ------------ |
| catboost_single_panel:0.50+catboost_seed_ensemble:0.05+xgboost:0.20+extratrees:0.10+randomforest:0.15 | 0.9221        | 0.8817      | 0.6050         | 0.4860       | 0.7543                          | 0.7427                     | 0.8562        | 0.9455       |
| catboost_single_panel:0.65+xgboost:0.15+extratrees:0.10+randomforest:0.10                             | 0.9218        | 0.8857      | 0.6041         | 0.4996       | 0.7529                          | 0.7480                     | 0.8530        | 0.9443       |
| catboost_single_panel:0.55+xgboost:0.20+extratrees:0.10+randomforest:0.15                             | 0.9218        | 0.8817      | 0.6044         | 0.4867       | 0.7531                          | 0.7435                     | 0.8557        | 0.9453       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.05+xgboost:0.15+extratrees:0.10+randomforest:0.10 | 0.9217        | 0.8845      | 0.6042         | 0.4958       | 0.7563                          | 0.7477                     | 0.8535        | 0.9447       |
| catboost_single_panel:0.60+xgboost:0.20+extratrees:0.05+randomforest:0.15                             | 0.9217        | 0.8809      | 0.6041         | 0.4870       | 0.7534                          | 0.7445                     | 0.8545        | 0.9446       |
| catboost_single_panel:0.45+catboost_seed_ensemble:0.10+xgboost:0.20+extratrees:0.10+randomforest:0.15 | 0.9216        | 0.8817      | 0.6037         | 0.4860       | 0.7526                          | 0.7427                     | 0.8560        | 0.9454       |
| catboost_single_panel:0.50+catboost_seed_ensemble:0.05+xgboost:0.25+extratrees:0.05+randomforest:0.15 | 0.9216        | 0.8821      | 0.6031         | 0.4902       | 0.7534                          | 0.7456                     | 0.8549        | 0.9444       |
| catboost_single_panel:0.55+catboost_seed_ensemble:0.05+xgboost:0.20+extratrees:0.10+randomforest:0.10 | 0.9216        | 0.8828      | 0.6047         | 0.4909       | 0.7565                          | 0.7457                     | 0.8542        | 0.9449       |
| catboost_single_panel:0.45+catboost_seed_ensemble:0.15+xgboost:0.20+extratrees:0.10+randomforest:0.10 | 0.9216        | 0.8818      | 0.6051         | 0.4862       | 0.7524                          | 0.7433                     | 0.8544        | 0.9451       |
| catboost_single_panel:0.65+xgboost:0.15+extratrees:0.15+randomforest:0.05                             | 0.9216        | 0.8863      | 0.6033         | 0.5012       | 0.7526                          | 0.7487                     | 0.8525        | 0.9443       |
| catboost_single_panel:0.60+xgboost:0.25+extratrees:0.10+randomforest:0.05                             | 0.9216        | 0.8842      | 0.6045         | 0.4943       | 0.7555                          | 0.7468                     | 0.8519        | 0.9440       |
| catboost_single_panel:0.40+catboost_seed_ensemble:0.20+xgboost:0.20+extratrees:0.10+randomforest:0.10 | 0.9216        | 0.8823      | 0.6056         | 0.4878       | 0.7538                          | 0.7440                     | 0.8543        | 0.9451       |

## Dosyalar
- `all_transformed_blend_candidates.csv`: tüm panel/ağırlık adayları.
- `macro_transformed_blend_summary.csv`: aynı ağırlık tüm panellerde kullanılırsa macro sıralama.
- `selected_panel_blends.csv`: panel bazlı seçilen transformed blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF skorları ve label kolonları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `model_params.json`: transform ve grid ayarları.

## Not
Bu skorlar transform sonrası probability gibi yorumlanmamalı; threshold taraması için sıralama/skor olarak kullanılıyor.
