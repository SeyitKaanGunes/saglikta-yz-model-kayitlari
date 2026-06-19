# lightgbm panel seed ensemble - seyitkaangunes_06.06.2026-15.17_pdrtree

## Amaç
CatBoost'ta seçilen test-like preprocessing yaklaşımını farklı model ailesiyle denemek.

Kayıt konumu: `lightgbm/seyitkaangunes_06.06.2026-15.17_pdrtree/`

## Model ve Preprocessing
- Model: `lightgbm`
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
| cftr | 0.9200 ± 0.0288 | 0.9353 ± 0.0155 | 0.8844 ± 0.0278 | 0.9730 ± 0.0085 | 0.6933 ± 0.1287 |
| kanser | 0.8944 ± 0.0324 | 0.9250 ± 0.0206 | 0.9094 ± 0.0434 | 0.9441 ± 0.0323 | 0.8222 ± 0.0517 |
| master | 0.8674 ± 0.0047 | 0.8920 ± 0.0039 | 0.8393 ± 0.0133 | 0.9187 ± 0.0113 | 0.7634 ± 0.0132 |
| pah | 0.9150 ± 0.0258 | 0.9275 ± 0.0239 | 0.7951 ± 0.0672 | 0.9412 ± 0.0312 | 0.6479 ± 0.0709 |

## CatBoost Panel Referansına Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | +0.0011 | -0.0069 | +0.0000 | +0.0023 | -0.0244 |
| kanser | -0.0148 | +0.0022 | -0.0025 | -0.0053 | -0.0132 |
| master | -0.0183 | -0.0005 | +0.0100 | +0.0022 | +0.0342 |
| pah | -0.0114 | -0.0057 | +0.0404 | +0.0092 | -0.0167 |

## OOF Threshold
| Veri seti | OOF best threshold | OOF best F1 | OOF F1@0.5 | OOF ROC-AUC | OOF PR-AUC |
|---|---:|---:|---:|---:|---:|
| cftr | 0.3726 | 0.9271 | 0.9206 | 0.8714 | 0.9687 |
| kanser | 0.1984 | 0.9129 | 0.8946 | 0.9061 | 0.9370 |
| master | 0.3691 | 0.8898 | 0.8674 | 0.8397 | 0.9192 |
| pah | 0.3220 | 0.9201 | 0.9150 | 0.7871 | 0.9337 |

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
