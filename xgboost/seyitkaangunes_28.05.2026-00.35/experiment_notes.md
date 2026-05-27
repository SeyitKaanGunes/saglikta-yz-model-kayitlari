# xgboost panel seed ensemble - seyitkaangunes_28.05.2026-00.35

## Amaç
CatBoost'ta seçilen test-like preprocessing yaklaşımını farklı model ailesiyle denemek.

Kayıt konumu: `xgboost/seyitkaangunes_28.05.2026-00.35/`

## Model ve Preprocessing
- Model: `xgboost`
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
| cftr | 0.8579 ± 0.0687 | 0.9225 ± 0.0309 | 0.7422 ± 0.0803 | 0.9324 ± 0.0207 | 0.6378 ± 0.1073 |
| kanser | 0.8772 ± 0.0448 | 0.9237 ± 0.0320 | 0.9060 ± 0.0434 | 0.9455 ± 0.0291 | 0.8072 ± 0.0611 |
| master | 0.8584 ± 0.0073 | 0.8913 ± 0.0058 | 0.8397 ± 0.0138 | 0.9185 ± 0.0112 | 0.7673 ± 0.0129 |
| pah | 0.8858 ± 0.0249 | 0.9274 ± 0.0174 | 0.7972 ± 0.0684 | 0.9430 ± 0.0332 | 0.6817 ± 0.0787 |

## CatBoost Panel Referansına Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0611 | -0.0197 | -0.1422 | -0.0383 | -0.0800 |
| kanser | -0.0320 | +0.0010 | -0.0060 | -0.0039 | -0.0282 |
| master | -0.0272 | -0.0013 | +0.0105 | +0.0020 | +0.0381 |
| pah | -0.0406 | -0.0057 | +0.0425 | +0.0110 | +0.0170 |

## OOF Threshold
| Veri seti | OOF best threshold | OOF best F1 | OOF F1@0.5 | OOF ROC-AUC | OOF PR-AUC |
|---|---:|---:|---:|---:|---:|
| cftr | 0.2690 | 0.9231 | 0.8603 | 0.7471 | 0.9278 |
| kanser | 0.2927 | 0.9094 | 0.8780 | 0.9022 | 0.9394 |
| master | 0.2922 | 0.8892 | 0.8584 | 0.8403 | 0.9193 |
| pah | 0.2244 | 0.9205 | 0.8860 | 0.7925 | 0.9360 |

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
