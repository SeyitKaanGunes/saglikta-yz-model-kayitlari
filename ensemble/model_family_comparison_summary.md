# Model ailesi final karsilastirma ozeti

Bu ozet CatBoost panel tek secimi, CatBoost seed ensemble, XGBoost, ExtraTrees, RandomForest ve OOF probability blend sonuclarini ayni tabloda toplar.

## Kisa karar
- En iyi OOF F1@0.5 sonucu panel bazli probability blend ile geldi: macro F1@0.5 `0.9172`.
- CatBoost panel tek model macro F1@0.5 `0.9100`; panel blend buna gore `+0.0072` macro F1 kazandiriyor.
- Tek model ailesi olarak CatBoost hala ana model. XGBoost/RandomForest/ExtraTrees tek basina geride, ama blend icinde MASTER/PAH/KANSER tarafinda tamamlayici sinyal veriyor.
- Daha konservatif final istenirse makro en iyi global blend: `catboost_single_panel:0.80 + catboost_seed_ensemble:0.10 + randomforest:0.10`, macro F1@0.5 `0.9143`.

## Makro model siralamasi
| model_family           | macro_f1_05 | macro_best_f1 | macro_balanced_accuracy | macro_roc_auc | macro_pr_auc |
| ---------------------- | ----------- | ------------- | ----------------------- | ------------- | ------------ |
| panel_specific_blend   | 0.9172      | 0.9183        | 0.7425                  | 0.8582        | 0.9472       |
| catboost_panel_single  | 0.9100      | 0.9227        | 0.7368                  | 0.8451        | 0.9421       |
| catboost_seed_ensemble | 0.9084      | 0.9242        | 0.7317                  | 0.8511        | 0.9446       |
| randomforest           | 0.8979      | 0.9193        | 0.6655                  | 0.8631        | 0.9472       |
| extratrees             | 0.8919      | 0.9144        | 0.6656                  | 0.8300        | 0.9376       |
| xgboost                | 0.8698      | 0.9163        | 0.7235                  | 0.8213        | 0.9349       |

## Panel bazli secilen blendler
| dataset | blend                                                   | f1_05  | best_f1 | balanced_accuracy_05 | roc_auc | pr_auc | best_threshold |
| ------- | ------------------------------------------------------- | ------ | ------- | -------------------- | ------- | ------ | -------------- |
| cftr    | catboost_single_panel:0.50+catboost_seed_ensemble:0.50  | 0.9312 | 0.9362  | 0.7270               | 0.8847  | 0.9704 | 0.5169         |
| kanser  | catboost_single_panel:0.70+xgboost:0.08+extratrees:0.23 | 0.9141 | 0.9141  | 0.8456               | 0.9100  | 0.9476 | 0.4991         |
| master  | catboost_single_panel:0.40+randomforest:0.60            | 0.8921 | 0.8931  | 0.7345               | 0.8507  | 0.9264 | 0.4223         |
| pah     | catboost_single_panel:0.50+randomforest:0.50            | 0.9315 | 0.9299  | 0.6629               | 0.7876  | 0.9442 | 0.5247         |

## Panel blend - CatBoost tek panel farki
| dataset | f1_05_delta_vs_catboost_panel_single | best_f1_delta_vs_catboost_panel_single | balanced_accuracy_delta_vs_catboost_panel_single | roc_auc_delta_vs_catboost_panel_single | pr_auc_delta_vs_catboost_panel_single |
| ------- | ------------------------------------ | -------------------------------------- | ------------------------------------------------ | -------------------------------------- | ------------------------------------- |
| cftr    | +0.0122                              | -0.0060                                | +0.0092                                          | +0.0002                                | -0.0002                               |
| kanser  | +0.0049                              | -0.0087                                | +0.0102                                          | -0.0020                                | -0.0018                               |
| master  | +0.0065                              | +0.0005                                | +0.0052                                          | +0.0215                                | +0.0099                               |
| pah     | +0.0051                              | -0.0033                                | -0.0018                                          | +0.0328                                | +0.0122                               |

## En iyi global blend adaylari
| blend                                                                    | macro_f1_05 | macro_best_f1 | macro_balanced_accuracy_05 | macro_roc_auc | macro_pr_auc |
| ------------------------------------------------------------------------ | ----------- | ------------- | -------------------------- | ------------- | ------------ |
| catboost_single_panel:0.80+catboost_seed_ensemble:0.10+randomforest:0.10 | 0.9143      | 0.9148        | 0.7389                     | 0.8490        | 0.9419       |
| catboost_single_panel:0.80+catboost_seed_ensemble:0.05+randomforest:0.15 | 0.9142      | 0.9152        | 0.7386                     | 0.8512        | 0.9426       |
| catboost_single_panel:0.70+catboost_seed_ensemble:0.15+randomforest:0.15 | 0.9141      | 0.9139        | 0.7382                     | 0.8513        | 0.9428       |
| catboost_single_panel:0.80+catboost_seed_ensemble:0.05+extratrees:0.15   | 0.9137      | 0.9141        | 0.7390                     | 0.8499        | 0.9440       |
| catboost_single_panel:0.70+catboost_seed_ensemble:0.15+extratrees:0.15   | 0.9137      | 0.9142        | 0.7382                     | 0.8501        | 0.9441       |

## Tum model aileleri - panel metrikleri
| dataset | model_family           | run_folder                      | f1_05  | f1_05_delta_vs_catboost_panel_single | best_f1 | balanced_accuracy | roc_auc | pr_auc |
| ------- | ---------------------- | ------------------------------- | ------ | ------------------------------------ | ------- | ----------------- | ------- | ------ |
| cftr    | panel_specific_blend   | seyitkaangunes_28.05.2026-01.08 | 0.9312 | +0.0122                              | 0.9362  | 0.7270            | 0.8847  | 0.9704 |
| cftr    | catboost_panel_single  | seyitkaangunes_27.05.2026-23.53 | 0.9190 | +0.0000                              | 0.9422  | 0.7178            | 0.8844  | 0.9706 |
| cftr    | catboost_seed_ensemble | seyitkaangunes_28.05.2026-00.10 | 0.9179 | -0.0011                              | 0.9476  | 0.7178            | 0.8989  | 0.9751 |
| cftr    | randomforest           | seyitkaangunes_28.05.2026-00.45 | 0.9046 | -0.0144                              | 0.9395  | 0.5450            | 0.9039  | 0.9786 |
| cftr    | extratrees             | seyitkaangunes_28.05.2026-00.40 | 0.8956 | -0.0234                              | 0.9256  | 0.5000            | 0.8128  | 0.9531 |
| cftr    | xgboost                | seyitkaangunes_28.05.2026-00.35 | 0.8579 | -0.0611                              | 0.9225  | 0.6378            | 0.7422  | 0.9324 |
| kanser  | panel_specific_blend   | seyitkaangunes_28.05.2026-01.08 | 0.9141 | +0.0049                              | 0.9141  | 0.8456            | 0.9100  | 0.9476 |
| kanser  | catboost_panel_single  | seyitkaangunes_27.05.2026-23.40 | 0.9092 | +0.0000                              | 0.9228  | 0.8354            | 0.9120  | 0.9494 |
| kanser  | catboost_seed_ensemble | seyitkaangunes_28.05.2026-00.10 | 0.9073 | -0.0019                              | 0.9265  | 0.8312            | 0.9140  | 0.9514 |
| kanser  | randomforest           | seyitkaangunes_28.05.2026-00.45 | 0.8991 | -0.0101                              | 0.9213  | 0.8190            | 0.9057  | 0.9411 |
| kanser  | extratrees             | seyitkaangunes_28.05.2026-00.40 | 0.8932 | -0.0161                              | 0.9244  | 0.8292            | 0.9028  | 0.9466 |
| kanser  | xgboost                | seyitkaangunes_28.05.2026-00.35 | 0.8772 | -0.0320                              | 0.9237  | 0.8072            | 0.9060  | 0.9455 |
| master  | panel_specific_blend   | seyitkaangunes_28.05.2026-01.08 | 0.8921 | +0.0065                              | 0.8931  | 0.7345            | 0.8507  | 0.9264 |
| master  | catboost_seed_ensemble | seyitkaangunes_28.05.2026-00.10 | 0.8865 | +0.0009                              | 0.8907  | 0.7310            | 0.8325  | 0.9176 |
| master  | catboost_panel_single  | seyitkaangunes_27.05.2026-23.48 | 0.8856 | +0.0000                              | 0.8926  | 0.7293            | 0.8292  | 0.9165 |
| master  | randomforest           | seyitkaangunes_28.05.2026-00.45 | 0.8749 | -0.0107                              | 0.8843  | 0.7275            | 0.8383  | 0.9206 |
| master  | xgboost                | seyitkaangunes_28.05.2026-00.35 | 0.8584 | -0.0272                              | 0.8913  | 0.7673            | 0.8397  | 0.9185 |
| master  | extratrees             | seyitkaangunes_28.05.2026-00.40 | 0.8576 | -0.0280                              | 0.8758  | 0.7145            | 0.8183  | 0.9151 |
| pah     | panel_specific_blend   | seyitkaangunes_28.05.2026-01.08 | 0.9315 | +0.0051                              | 0.9299  | 0.6629            | 0.7876  | 0.9442 |
| pah     | catboost_panel_single  | seyitkaangunes_27.05.2026-23.14 | 0.9264 | +0.0000                              | 0.9332  | 0.6647            | 0.7547  | 0.9320 |
| pah     | catboost_seed_ensemble | seyitkaangunes_28.05.2026-00.10 | 0.9219 | -0.0045                              | 0.9318  | 0.6470            | 0.7592  | 0.9345 |
| pah     | extratrees             | seyitkaangunes_28.05.2026-00.40 | 0.9213 | -0.0051                              | 0.9317  | 0.6185            | 0.7862  | 0.9357 |
| pah     | randomforest           | seyitkaangunes_28.05.2026-00.45 | 0.9129 | -0.0135                              | 0.9322  | 0.5705            | 0.8045  | 0.9485 |
| pah     | xgboost                | seyitkaangunes_28.05.2026-00.35 | 0.8858 | -0.0406                              | 0.9274  | 0.6817            | 0.7972  | 0.9430 |

## Sonraki teknik karar
- Final submission hazirlanacaksa once panel blend pipeline paketlenmeli: her panel icin kaynak modellerin final olasiliklari uretilecek, sonra `panel_best_blends.csv` agirliklari uygulanacak.
- Hidden testte OOF agirlik overfit riski istenmiyorsa global blend daha guvenli: `0.80 CatBoost panel single + 0.10 CatBoost seed ensemble + 0.10 RandomForest`.
