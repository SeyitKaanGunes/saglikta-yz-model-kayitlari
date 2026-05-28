# Official-like blend search - seyitkaangunes_28.05.2026-10.22

## Amaç
Önceki panel blend araması F1@0.5 hedefliydi. Bu koşu aynı OOF kaynaklarını MCC, MCC-threshold, balanced accuracy ve F1 hedeflerine göre tekrar tarar.

Seçim objective: `mcc_05`

## Seçilen Panel Blendleri
| dataset | selection_objective | blend                                                   | mcc_05 | best_mcc | f1_05  | best_f1 | balanced_accuracy_05 | roc_auc | pr_auc | best_mcc_threshold |
| ------- | ------------------- | ------------------------------------------------------- | ------ | -------- | ------ | ------- | -------------------- | ------- | ------ | ------------------ |
| cftr    | mcc_05              | catboost_single_panel:0.40+xgboost:0.60                 | 0.5786 | 0.5786   | 0.9305 | 0.9305  | 0.7452               | 0.8265  | 0.9511 | 0.5000             |
| kanser  | mcc_05              | catboost_single_panel:0.50+xgboost:0.25+extratrees:0.25 | 0.7125 | 0.7125   | 0.9134 | 0.9141  | 0.8502               | 0.9108  | 0.9481 | 0.5000             |
| master  | mcc_05              | catboost_single_panel:0.40+randomforest:0.60            | 0.5393 | 0.5441   | 0.8921 | 0.8931  | 0.7345               | 0.8507  | 0.9264 | 0.5207             |
| pah     | mcc_05              | catboost_single_panel:0.50+randomforest:0.50            | 0.4850 | 0.4850   | 0.9315 | 0.9315  | 0.6629               | 0.7876  | 0.9442 | 0.5000             |

## Objective Bazında Panel En İyileri
| dataset | selection_objective  | blend                                                   | mcc_05 | best_mcc | f1_05  | best_f1 | balanced_accuracy_05 | roc_auc | pr_auc | best_mcc_threshold |
| ------- | -------------------- | ------------------------------------------------------- | ------ | -------- | ------ | ------- | -------------------- | ------- | ------ | ------------------ |
| cftr    | mcc_05               | catboost_single_panel:0.40+xgboost:0.60                 | 0.5786 | 0.5786   | 0.9305 | 0.9305  | 0.7452               | 0.8265  | 0.9511 | 0.5000             |
| kanser  | mcc_05               | catboost_single_panel:0.50+xgboost:0.25+extratrees:0.25 | 0.7125 | 0.7125   | 0.9134 | 0.9141  | 0.8502               | 0.9108  | 0.9481 | 0.5000             |
| master  | mcc_05               | catboost_single_panel:0.40+randomforest:0.60            | 0.5393 | 0.5441   | 0.8921 | 0.8931  | 0.7345               | 0.8507  | 0.9264 | 0.5207             |
| pah     | mcc_05               | catboost_single_panel:0.50+randomforest:0.50            | 0.4850 | 0.4850   | 0.9315 | 0.9315  | 0.6629               | 0.7876  | 0.9442 | 0.5000             |
| cftr    | best_mcc             | catboost_seed_ensemble:0.30+extratrees:0.70             | 0.4003 | 0.6531   | 0.9137 | 0.9412  | 0.5952               | 0.8788  | 0.9685 | 0.6390             |
| kanser  | best_mcc             | catboost_single_panel:0.50+xgboost:0.25+extratrees:0.25 | 0.7125 | 0.7125   | 0.9134 | 0.9141  | 0.8502               | 0.9108  | 0.9481 | 0.5000             |
| master  | best_mcc             | catboost_single_panel:0.50+randomforest:0.50            | 0.5371 | 0.5490   | 0.8917 | 0.8924  | 0.7332               | 0.8504  | 0.9268 | 0.5310             |
| pah     | best_mcc             | xgboost:0.10+randomforest:0.90                          | 0.3411 | 0.5106   | 0.9184 | 0.9298  | 0.6032               | 0.7946  | 0.9470 | 0.5921             |
| cftr    | balanced_accuracy_05 | catboost_single_panel:0.40+xgboost:0.60                 | 0.5786 | 0.5786   | 0.9305 | 0.9305  | 0.7452               | 0.8265  | 0.9511 | 0.5000             |
| kanser  | balanced_accuracy_05 | catboost_single_panel:0.50+xgboost:0.25+extratrees:0.25 | 0.7125 | 0.7125   | 0.9134 | 0.9141  | 0.8502               | 0.9108  | 0.9481 | 0.5000             |
| master  | balanced_accuracy_05 | xgboost:0.60+extratrees:0.40                            | 0.5263 | 0.5325   | 0.8679 | 0.8849  | 0.7699               | 0.8418  | 0.9221 | 0.4846             |
| pah     | balanced_accuracy_05 | xgboost:0.80+extratrees:0.20                            | 0.4305 | 0.4339   | 0.9088 | 0.9228  | 0.7081               | 0.7956  | 0.9369 | 0.3756             |
| cftr    | f1_05                | catboost_single_panel:0.50+catboost_seed_ensemble:0.50  | 0.5726 | 0.6109   | 0.9312 | 0.9362  | 0.7270               | 0.8847  | 0.9704 | 0.5169             |
| kanser  | f1_05                | catboost_single_panel:0.70+xgboost:0.08+extratrees:0.23 | 0.7108 | 0.7108   | 0.9141 | 0.9141  | 0.8456               | 0.9100  | 0.9476 | 0.5000             |
| master  | f1_05                | catboost_single_panel:0.40+randomforest:0.60            | 0.5393 | 0.5441   | 0.8921 | 0.8931  | 0.7345               | 0.8507  | 0.9264 | 0.5207             |
| pah     | f1_05                | catboost_single_panel:0.50+randomforest:0.50            | 0.4850 | 0.4850   | 0.9315 | 0.9315  | 0.6629               | 0.7876  | 0.9442 | 0.5000             |

## MCC Makro En İyi Global Blendler
| blend                                                                    | macro_mcc_05 | macro_best_mcc | macro_f1_05 | macro_best_f1 | macro_balanced_accuracy_05 | macro_roc_auc | macro_pr_auc |
| ------------------------------------------------------------------------ | ------------ | -------------- | ----------- | ------------- | -------------------------- | ------------- | ------------ |
| catboost_single_panel:0.80+catboost_seed_ensemble:0.10+randomforest:0.10 | 0.5610       | 0.5714         | 0.9143      | 0.9154        | 0.7389                     | 0.8490        | 0.9419       |
| catboost_single_panel:0.80+catboost_seed_ensemble:0.05+randomforest:0.15 | 0.5605       | 0.5722         | 0.9142      | 0.9157        | 0.7386                     | 0.8512        | 0.9426       |
| catboost_single_panel:0.60+xgboost:0.30+randomforest:0.10                | 0.5603       | 0.5838         | 0.9124      | 0.9179        | 0.7453                     | 0.8517        | 0.9426       |
| catboost_single_panel:0.70+catboost_seed_ensemble:0.15+randomforest:0.15 | 0.5599       | 0.5637         | 0.9141      | 0.9152        | 0.7382                     | 0.8513        | 0.9428       |
| catboost_single_panel:0.60+xgboost:0.30+extratrees:0.10                  | 0.5596       | 0.5832         | 0.9122      | 0.9180        | 0.7450                     | 0.8516        | 0.9441       |
| catboost_single_panel:0.80+xgboost:0.10+randomforest:0.10                | 0.5580       | 0.5679         | 0.9132      | 0.9156        | 0.7402                     | 0.8516        | 0.9428       |
| catboost_single_panel:0.70+catboost_seed_ensemble:0.15+extratrees:0.15   | 0.5574       | 0.5647         | 0.9137      | 0.9154        | 0.7382                     | 0.8501        | 0.9441       |
| catboost_single_panel:0.80+xgboost:0.05+randomforest:0.15                | 0.5572       | 0.5651         | 0.9136      | 0.9155        | 0.7382                     | 0.8525        | 0.9432       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.10+xgboost:0.30      | 0.5572       | 0.5796         | 0.9114      | 0.9168        | 0.7482                     | 0.8484        | 0.9420       |
| catboost_single_panel:0.70+catboost_seed_ensemble:0.23+xgboost:0.08      | 0.5569       | 0.5706         | 0.9129      | 0.9159        | 0.7402                     | 0.8472        | 0.9422       |
| catboost_single_panel:0.80+catboost_seed_ensemble:0.05+extratrees:0.15   | 0.5565       | 0.5646         | 0.9137      | 0.9156        | 0.7390                     | 0.8499        | 0.9440       |
| catboost_single_panel:0.70+xgboost:0.30                                  | 0.5565       | 0.5728         | 0.9115      | 0.9164        | 0.7486                     | 0.8485        | 0.9419       |

## Önceki F1 Blend'e Göre Fark
Karşılaştırma referansı: `ensemble/seyitkaangunes_28.05.2026-01.08`, threshold `0.5`.

| metric | önceki macro | yeni macro | delta |
| ------ | ------------ | ---------- | ----- |
| MCC | 0.5769 | 0.5788 | +0.0019 |
| F1 | 0.9172 | 0.9169 | -0.0003 |
| Balanced accuracy | 0.7425 | 0.7482 | +0.0057 |
| Accuracy | 0.8683 | 0.8683 | +0.0000 |
| ROC-AUC | 0.8582 | 0.8439 | -0.0143 |
| PR-AUC | 0.9472 | 0.9425 | -0.0047 |

Panel bazında MCC artışı CFTR ve KANSER'den geldi; MASTER ve PAH aynı blend ile kaldı.

| dataset | eski MCC | yeni MCC | delta MCC | eski balanced acc | yeni balanced acc | delta balanced acc |
| ------- | -------- | -------- | --------- | ----------------- | ----------------- | ------------------ |
| cftr | 0.5726 | 0.5786 | +0.0060 | 0.7270 | 0.7452 | +0.0183 |
| kanser | 0.7108 | 0.7125 | +0.0017 | 0.8456 | 0.8502 | +0.0046 |
| master | 0.5393 | 0.5393 | +0.0000 | 0.7345 | 0.7345 | +0.0000 |
| pah | 0.4850 | 0.4850 | +0.0000 | 0.6629 | 0.6629 | +0.0000 |

## Dosyalar
- `all_official_like_blend_candidates.csv`: tüm adaylar ve MCC/F1/balanced metrics.
- `macro_official_like_blend_summary.csv`: makro MCC odaklı global sıralama.
- `panel_best_by_objective.csv`: panel ve objective bazında en iyi blendler.
- `selected_panel_blends.csv`: bu koşunun seçilen objective'ine göre panel blendleri.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları.
