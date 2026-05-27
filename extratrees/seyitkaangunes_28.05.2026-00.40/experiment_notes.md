# extratrees panel seed ensemble - seyitkaangunes_28.05.2026-00.40

## Amaç
CatBoost'ta seçilen test-like preprocessing yaklaşımını farklı model ailesiyle denemek.

Kayıt konumu: `extratrees/seyitkaangunes_28.05.2026-00.40/`

## Model ve Preprocessing
- Model: `extratrees`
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
| cftr | 0.8956 ± 0.0098 | 0.9256 ± 0.0211 | 0.8128 ± 0.0633 | 0.9531 ± 0.0201 | 0.5000 ± 0.0000 |
| kanser | 0.8932 ± 0.0417 | 0.9244 ± 0.0256 | 0.9028 ± 0.0564 | 0.9466 ± 0.0341 | 0.8292 ± 0.0602 |
| master | 0.8576 ± 0.0072 | 0.8758 ± 0.0048 | 0.8183 ± 0.0205 | 0.9151 ± 0.0116 | 0.7145 ± 0.0193 |
| pah | 0.9213 ± 0.0245 | 0.9317 ± 0.0229 | 0.7862 ± 0.0987 | 0.9357 ± 0.0441 | 0.6185 ± 0.0942 |

## CatBoost Panel Referansına Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0234 | -0.0166 | -0.0717 | -0.0176 | -0.2178 |
| kanser | -0.0161 | +0.0017 | -0.0092 | -0.0028 | -0.0061 |
| master | -0.0280 | -0.0167 | -0.0110 | -0.0014 | -0.0147 |
| pah | -0.0051 | -0.0014 | +0.0315 | +0.0037 | -0.0461 |

## OOF Threshold
| Veri seti | OOF best threshold | OOF best F1 | OOF F1@0.5 | OOF ROC-AUC | OOF PR-AUC |
|---|---:|---:|---:|---:|---:|
| cftr | 0.6007 | 0.9184 | 0.8955 | 0.7942 | 0.9414 |
| kanser | 0.4202 | 0.9117 | 0.8935 | 0.9003 | 0.9439 |
| master | 0.4299 | 0.8734 | 0.8576 | 0.8168 | 0.9136 |
| pah | 0.5480 | 0.9224 | 0.9212 | 0.7757 | 0.9353 |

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
