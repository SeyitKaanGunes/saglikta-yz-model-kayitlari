# randomforest panel seed ensemble - seyitkaangunes_28.05.2026-00.45

## Amaç
CatBoost'ta seçilen test-like preprocessing yaklaşımını farklı model ailesiyle denemek.

Kayıt konumu: `randomforest/seyitkaangunes_28.05.2026-00.45/`

## Model ve Preprocessing
- Model: `randomforest`
- Seeds: `42, 52, 62`
- Validation missing policy: `mean_mode`
- Numeric: panel bazlı high-missing threshold ile kolon düşürme + train-fold mean imputation.
- Categorical: train-fold mode fill + ordinal encoding. Encoder fold içinde fit edildi.

## Panel Ayarları
| Veri seti | Drop threshold | CatBoost referansı |
|---|---:|---|
| master | 0.90 | `seyitkaangunes_27.05.2026-23.48` |
| cftr | 0.85 | `seyitkaangunes_27.05.2026-23.53` |
| pah | 0.90 | `seyitkaangunes_27.05.2026-23.14` |
| kanser | 0.95 | `seyitkaangunes_27.05.2026-23.40` |

## CV Sonuçları
| Veri seti | F1@0.5 | En iyi fold eşiği F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9046 ± 0.0103 | 0.9395 ± 0.0213 | 0.9039 ± 0.0379 | 0.9786 ± 0.0101 | 0.5450 ± 0.0622 |
| kanser | 0.8991 ± 0.0389 | 0.9213 ± 0.0248 | 0.9057 ± 0.0521 | 0.9411 ± 0.0380 | 0.8190 ± 0.0496 |
| master | 0.8749 ± 0.0069 | 0.8843 ± 0.0027 | 0.8383 ± 0.0173 | 0.9206 ± 0.0136 | 0.7275 ± 0.0109 |
| pah | 0.9129 ± 0.0174 | 0.9322 ± 0.0242 | 0.8045 ± 0.0841 | 0.9485 ± 0.0263 | 0.5705 ± 0.0555 |

## CatBoost Panel Referansına Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0144 | -0.0027 | +0.0194 | +0.0079 | -0.1728 |
| kanser | -0.0101 | -0.0015 | -0.0062 | -0.0084 | -0.0163 |
| master | -0.0107 | -0.0083 | +0.0091 | +0.0041 | -0.0018 |
| pah | -0.0135 | -0.0010 | +0.0498 | +0.0165 | -0.0942 |

## OOF Threshold
| Veri seti | OOF best threshold | OOF best F1 | OOF F1@0.5 | OOF ROC-AUC | OOF PR-AUC |
|---|---:|---:|---:|---:|---:|
| cftr | 0.6296 | 0.9223 | 0.9045 | 0.9016 | 0.9770 |
| kanser | 0.4485 | 0.9130 | 0.8998 | 0.9041 | 0.9360 |
| master | 0.3834 | 0.8811 | 0.8749 | 0.8380 | 0.9195 |
| pah | 0.6128 | 0.9267 | 0.9129 | 0.7928 | 0.9464 |

## Dosyalar
- `model_params.json`: model, seed listesi, panel config ve parametreler.
- `models/<dataset>/seed_*.pkl`: final seed modelleri.
- `preprocessors/*`: preprocessing state.
- `results_summary.csv`: fold ortalama metrikleri.
- `comparison_to_catboost_panel.csv`: CatBoost panel referansına göre fark.
- `oof_thresholds.csv`: dataset bazlı OOF threshold önerileri.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: OOF ensemble ve seed olasılıkları.
- `feature_importance_top50.csv`: seed/fold ortalama feature importance.
