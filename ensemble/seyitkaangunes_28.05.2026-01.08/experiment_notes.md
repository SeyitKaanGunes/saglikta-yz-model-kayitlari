# Ensemble blend search - seyitkaangunes_28.05.2026-01.08

## Amaç
CatBoost panel tek modelleri, CatBoost seed ensemble, XGBoost, ExtraTrees ve RandomForest OOF olasılıklarını karıştırarak panel bazlı en iyi blend ağırlıklarını bulmak.

Bu adım yeni model eğitmez; önceki OOF tahminleri üzerinde ağırlık araması yapar.

## Kaynaklar
- CatBoost panel tek model: `{'cftr': 'seyitkaangunes_27.05.2026-23.53', 'kanser': 'seyitkaangunes_27.05.2026-23.40', 'master': 'seyitkaangunes_27.05.2026-23.48', 'pah': 'seyitkaangunes_27.05.2026-23.14'}`
- CatBoost seed ensemble: `catboost/seyitkaangunes_28.05.2026-00.10`
- XGBoost: `xgboost/seyitkaangunes_28.05.2026-00.35`
- ExtraTrees: `extratrees/seyitkaangunes_28.05.2026-00.40`
- RandomForest: `randomforest/seyitkaangunes_28.05.2026-00.45`

## Panel Bazlı Seçilen Blendler
| dataset | blend                                                   | f1_05  | best_f1 | balanced_accuracy_05 | roc_auc | pr_auc | best_threshold |
| ------- | ------------------------------------------------------- | ------ | ------- | -------------------- | ------- | ------ | -------------- |
| cftr    | catboost_single_panel:0.50+catboost_seed_ensemble:0.50  | 0.9312 | 0.9362  | 0.7270               | 0.8847  | 0.9704 | 0.5169         |
| kanser  | catboost_single_panel:0.70+xgboost:0.08+extratrees:0.23 | 0.9141 | 0.9141  | 0.8456               | 0.9100  | 0.9476 | 0.4991         |
| master  | catboost_single_panel:0.40+randomforest:0.60            | 0.8921 | 0.8931  | 0.7345               | 0.8507  | 0.9264 | 0.4223         |
| pah     | catboost_single_panel:0.50+randomforest:0.50            | 0.9315 | 0.9299  | 0.6629               | 0.7876  | 0.9442 | 0.5247         |

## Makro En İyi Blendler
| blend                                                                    | macro_f1_05 | macro_best_f1 | macro_balanced_accuracy_05 | macro_roc_auc | macro_pr_auc |
| ------------------------------------------------------------------------ | ----------- | ------------- | -------------------------- | ------------- | ------------ |
| catboost_single_panel:0.80+catboost_seed_ensemble:0.10+randomforest:0.10 | 0.9143      | 0.9148        | 0.7389                     | 0.8490        | 0.9419       |
| catboost_single_panel:0.80+catboost_seed_ensemble:0.05+randomforest:0.15 | 0.9142      | 0.9152        | 0.7386                     | 0.8512        | 0.9426       |
| catboost_single_panel:0.70+catboost_seed_ensemble:0.15+randomforest:0.15 | 0.9141      | 0.9139        | 0.7382                     | 0.8513        | 0.9428       |
| catboost_single_panel:0.80+catboost_seed_ensemble:0.05+extratrees:0.15   | 0.9137      | 0.9141        | 0.7390                     | 0.8499        | 0.9440       |
| catboost_single_panel:0.70+catboost_seed_ensemble:0.15+extratrees:0.15   | 0.9137      | 0.9142        | 0.7382                     | 0.8501        | 0.9441       |
| catboost_single_panel:0.80+xgboost:0.05+randomforest:0.15                | 0.9136      | 0.9143        | 0.7382                     | 0.8525        | 0.9432       |
| catboost_single_panel:0.80+catboost_seed_ensemble:0.15+randomforest:0.05 | 0.9133      | 0.9135        | 0.7376                     | 0.8459        | 0.9411       |
| catboost_single_panel:0.80+xgboost:0.10+randomforest:0.10                | 0.9132      | 0.9152        | 0.7402                     | 0.8516        | 0.9428       |
| catboost_single_panel:0.50+catboost_seed_ensemble:0.38+randomforest:0.12 | 0.9132      | 0.9144        | 0.7375                     | 0.8511        | 0.9431       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.30+randomforest:0.10 | 0.9132      | 0.9132        | 0.7376                     | 0.8497        | 0.9425       |
| catboost_single_panel:0.70+catboost_seed_ensemble:0.23+randomforest:0.08 | 0.9132      | 0.9136        | 0.7374                     | 0.8476        | 0.9418       |
| catboost_single_panel:0.60+catboost_seed_ensemble:0.30+extratrees:0.10   | 0.9131      | 0.9142        | 0.7377                     | 0.8493        | 0.9438       |

## Dosyalar
- `all_blend_candidates.csv`: tüm aday blend sonuçları.
- `macro_blend_summary.csv`: makro ortalama sıralama.
- `panel_best_blends.csv`: panel bazlı seçilen blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve threshold tahminleri.
- `model_params.json`: kaynak run id ve seçim politikası.
