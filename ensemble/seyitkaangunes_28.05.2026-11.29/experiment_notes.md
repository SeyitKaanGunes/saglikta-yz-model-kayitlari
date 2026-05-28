# Fine F1 blend search - seyitkaangunes_28.05.2026-11.29

## Amaç
Resmi metrik F1 olduğu için mevcut beş OOF kaynak modelinin olasılıklarını daha geniş bir ağırlık gridinde taramak.

Bu koşu yeni model eğitmez. Önceki OOF tahminleri üzerinde `0.05` adımlı tam simplex ağırlık araması ve exact threshold taraması yapar.

Seçim objective: `best_f1`.

## Panel Bazlı Seçilen Blendler
| dataset | blend                                                                                                 | best_f1_threshold | best_f1 | f1_05  | best_mcc | mcc_05 | balanced_accuracy_best_f1_threshold | balanced_accuracy_05 | fp_best_f1_threshold | fn_best_f1_threshold |
| ------- | ----------------------------------------------------------------------------------------------------- | ----------------- | ------- | ------ | -------- | ------ | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | catboost_single_panel:0.15+catboost_seed_ensemble:0.25+xgboost:0.15+extratrees:0.25+randomforest:0.20 | 0.5665            | 0.9468  | 0.9223 | 0.6825   | 0.4880 | 0.7802                              | 0.6611               | 9                    | 1                    |
| kanser  | catboost_single_panel:0.25+xgboost:0.15+extratrees:0.30+randomforest:0.30                             | 0.4508            | 0.9192  | 0.9130 | 0.7212   | 0.7029 | 0.8401                              | 0.8368               | 33                   | 12                   |
| master  | catboost_single_panel:0.40+catboost_seed_ensemble:0.15+xgboost:0.20+extratrees:0.25                   | 0.4240            | 0.8951  | 0.8868 | 0.5449   | 0.5287 | 0.7274                              | 0.7403               | 394                  | 89                   |
| pah     | catboost_single_panel:0.10+xgboost:0.10+extratrees:0.70+randomforest:0.10                             | 0.5402            | 0.9319  | 0.9250 | 0.5123   | 0.4350 | 0.7032                              | 0.6565               | 35                   | 9                    |

## Seçilen Blend Özetleri
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8590         | 0.7237                  | 0.5386    | 0.9118   | 0.8707          | 0.9572       | 0.4901            | 550 | 435 | 185 | 2632 | 0.8369   | 0.7464            | 0.5466 | 0.8946 | 0.8582    | 0.9343 | 0.5584      |
| best_f1_threshold  | 0.8777         | 0.7627                  | 0.6152    | 0.9232   | 0.8823          | 0.9684       | 0.5570            | 514 | 471 | 111 | 2706 | 0.8469   | 0.7412            | 0.5703 | 0.9029 | 0.8517    | 0.9606 | 0.5218      |
| best_mcc_threshold | 0.8777         | 0.7627                  | 0.6152    | 0.9232   | 0.8823          | 0.9684       | 0.5570            | 514 | 471 | 111 | 2706 | 0.8469   | 0.7412            | 0.5703 | 0.9029 | 0.8517    | 0.9606 | 0.5218      |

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
