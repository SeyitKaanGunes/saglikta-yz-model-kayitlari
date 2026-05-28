# Fine F1 blend search - seyitkaangunes_28.05.2026-11.34

## Amaç
Resmi metrik F1 olduğu için mevcut beş OOF kaynak modelinin olasılıklarını daha geniş bir ağırlık gridinde taramak.

Bu koşu yeni model eğitmez. Önceki OOF tahminleri üzerinde `0.05` adımlı tam simplex ağırlık araması ve exact threshold taraması yapar.

Seçim objective: `f1_05`.

## Panel Bazlı Seçilen Blendler
| dataset | blend                                                                                                 | best_f1_threshold | best_f1 | f1_05  | best_mcc | mcc_05 | balanced_accuracy_best_f1_threshold | balanced_accuracy_05 | fp_best_f1_threshold | fn_best_f1_threshold |
| ------- | ----------------------------------------------------------------------------------------------------- | ----------------- | ------- | ------ | -------- | ------ | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | catboost_single_panel:0.15+catboost_seed_ensemble:0.45+xgboost:0.15+extratrees:0.20+randomforest:0.05 | 0.5044            | 0.9368  | 0.9368 | 0.6165   | 0.6096 | 0.7325                              | 0.7325               | 11                   | 1                    |
| kanser  | catboost_single_panel:0.40+catboost_seed_ensemble:0.05+xgboost:0.20+extratrees:0.20+randomforest:0.15 | 0.4358            | 0.9176  | 0.9158 | 0.7173   | 0.7173 | 0.8359                              | 0.8498               | 34                   | 12                   |
| master  | catboost_single_panel:0.30+catboost_seed_ensemble:0.10+xgboost:0.05+randomforest:0.55                 | 0.4219            | 0.8935  | 0.8933 | 0.5490   | 0.5457 | 0.7105                              | 0.7383               | 428                  | 68                   |
| pah     | catboost_single_panel:0.35+xgboost:0.10+randomforest:0.55                                             | 0.5051            | 0.9315  | 0.9315 | 0.4850   | 0.4850 | 0.6629                              | 0.6629               | 41                   | 4                    |

## Seçilen Blend Özetleri
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8717         | 0.7459                  | 0.5894    | 0.9193   | 0.8796          | 0.9634       | 0.5284            | 539 | 446 | 142 | 2675 | 0.8453   | 0.7484            | 0.5676 | 0.9010 | 0.8571    | 0.9496 | 0.5472      |
| best_f1_threshold  | 0.8708         | 0.7355                  | 0.5849    | 0.9199   | 0.8710          | 0.9749       | 0.4961            | 471 | 514 | 85  | 2732 | 0.8425   | 0.7240            | 0.5555 | 0.9012 | 0.8417    | 0.9698 | 0.4782      |
| best_mcc_threshold | 0.8719         | 0.7561                  | 0.5919    | 0.9190   | 0.8844          | 0.9569       | 0.5554            | 551 | 434 | 152 | 2665 | 0.8459   | 0.7527            | 0.5704 | 0.9009 | 0.8600    | 0.9460 | 0.5594      |

## En İyi Global Blendler
| blend                                                                                                 | macro_best_f1 | macro_f1_05 | macro_best_mcc | macro_mcc_05 | macro_balanced_accuracy_best_f1 | macro_balanced_accuracy_05 | macro_roc_auc | macro_pr_auc |
| ----------------------------------------------------------------------------------------------------- | ------------- | ----------- | -------------- | ------------ | ------------------------------- | -------------------------- | ------------- | ------------ |
| catboost_single_panel:0.20+catboost_seed_ensemble:0.15+xgboost:0.10+extratrees:0.45+randomforest:0.10 | 0.9219        | 0.9099      | 0.6018         | 0.5207       | 0.7509                          | 0.7131                     | 0.8584        | 0.9464       |
| catboost_single_panel:0.25+catboost_seed_ensemble:0.10+xgboost:0.15+extratrees:0.40+randomforest:0.10 | 0.9218        | 0.9090      | 0.6026         | 0.5168       | 0.7532                          | 0.7131                     | 0.8588        | 0.9465       |
| catboost_single_panel:0.20+catboost_seed_ensemble:0.10+xgboost:0.10+extratrees:0.40+randomforest:0.20 | 0.9217        | 0.9079      | 0.6020         | 0.5009       | 0.7512                          | 0.7035                     | 0.8606        | 0.9471       |
| catboost_single_panel:0.30+catboost_seed_ensemble:0.10+xgboost:0.20+extratrees:0.20+randomforest:0.20 | 0.9216        | 0.9119      | 0.6019         | 0.5414       | 0.7513                          | 0.7269                     | 0.8583        | 0.9466       |
| catboost_single_panel:0.25+catboost_seed_ensemble:0.05+xgboost:0.15+extratrees:0.35+randomforest:0.20 | 0.9216        | 0.9085      | 0.6016         | 0.5070       | 0.7507                          | 0.7085                     | 0.8605        | 0.9471       |
| catboost_single_panel:0.20+catboost_seed_ensemble:0.10+xgboost:0.15+extratrees:0.35+randomforest:0.20 | 0.9216        | 0.9077      | 0.6016         | 0.5045       | 0.7514                          | 0.7072                     | 0.8601        | 0.9470       |
| catboost_single_panel:0.15+catboost_seed_ensemble:0.20+xgboost:0.10+extratrees:0.35+randomforest:0.20 | 0.9214        | 0.9100      | 0.6006         | 0.5173       | 0.7490                          | 0.7104                     | 0.8604        | 0.9472       |
| catboost_single_panel:0.30+catboost_seed_ensemble:0.10+xgboost:0.20+extratrees:0.25+randomforest:0.15 | 0.9214        | 0.9118      | 0.6016         | 0.5412       | 0.7503                          | 0.7268                     | 0.8581        | 0.9466       |
| catboost_single_panel:0.15+catboost_seed_ensemble:0.20+xgboost:0.10+extratrees:0.45+randomforest:0.10 | 0.9214        | 0.9076      | 0.6002         | 0.5004       | 0.7498                          | 0.7036                     | 0.8582        | 0.9464       |
| catboost_single_panel:0.15+catboost_seed_ensemble:0.20+xgboost:0.10+extratrees:0.40+randomforest:0.15 | 0.9214        | 0.9094      | 0.6002         | 0.5156       | 0.7492                          | 0.7098                     | 0.8592        | 0.9466       |
| catboost_single_panel:0.25+catboost_seed_ensemble:0.10+xgboost:0.15+extratrees:0.35+randomforest:0.15 | 0.9214        | 0.9099      | 0.6008         | 0.5212       | 0.7483                          | 0.7140                     | 0.8592        | 0.9466       |
| catboost_single_panel:0.20+catboost_seed_ensemble:0.15+xgboost:0.15+extratrees:0.45+randomforest:0.05 | 0.9214        | 0.9083      | 0.5995         | 0.5144       | 0.7491                          | 0.7121                     | 0.8571        | 0.9462       |

## Dosyalar
- `all_fine_blend_candidates.csv`: tüm panel/ağırlık adayları.
- `macro_fine_blend_summary.csv`: aynı ağırlığı tüm panellerde kullanma makro sıralaması.
- `selected_panel_blends.csv`: panel bazlı seçilen fine-grid blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve label kolonları.
- `selected_summary.csv`: seçilen blendin macro ve pooled metrikleri.
- `model_params.json`: kaynak runlar, grid ve seçim politikası.

## Not
Threshold ve ağırlıklar OOF üzerinde seçildiği için hidden testte iyimserlik riski vardır. Yine de bu arama, F1'i resmi hedef kabul ettiğimiz durumda hangi yönde ilerlemenin mantıklı olduğunu gösterir.
