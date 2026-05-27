# CatBoost panel seed ensemble - seyitkaangunes_28.05.2026-00.10

## Amaç
Panel bazlı seçilmiş en iyi CatBoost preprocessing/model ayarlarını seed ensemble olarak çalıştırmak ve OOF threshold değerlerini çıkarmak.

Kayıt konumu: `catboost/seyitkaangunes_28.05.2026-00.10/`

## Ensemble
- Seeds: `42, 52, 62`
- Validation missing policy: `mean_mode`
- Her fold içinde aynı train/validation bölünmesiyle her seed ayrı model eğitildi; validasyon olasılıkları ortalanarak metrikler hesaplandı.
- Final klasörde her veri seti için full train üzerinde eğitilmiş seed modelleri `.cbm` olarak kaydedildi.

## Panel Ayarları
| Veri seti | Variant | Drop threshold | CatBoost preset | Tek model referansı |
|---|---|---:|---|---|
| master | `drop_high_missing_mean_impute` | 0.90 | `deeper_regularized` | `seyitkaangunes_27.05.2026-23.48` |
| cftr | `drop_high_missing_mean_impute` | 0.85 | `baseline` | `seyitkaangunes_27.05.2026-23.53` |
| pah | `drop_high_missing_mean_impute` | 0.90 | `baseline` | `seyitkaangunes_27.05.2026-23.14` |
| kanser | `drop_high_missing_mean_impute` | 0.95 | `baseline` | `seyitkaangunes_27.05.2026-23.40` |

## CV Sonuçları
| Veri seti | F1@0.5 | En iyi fold eşiği F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9179 ± 0.0406 | 0.9476 ± 0.0176 | 0.8989 ± 0.0219 | 0.9751 ± 0.0071 | 0.7178 ± 0.0573 |
| kanser | 0.9073 ± 0.0402 | 0.9265 ± 0.0288 | 0.9140 ± 0.0506 | 0.9514 ± 0.0332 | 0.8312 ± 0.0720 |
| master | 0.8865 ± 0.0054 | 0.8907 ± 0.0044 | 0.8325 ± 0.0199 | 0.9176 ± 0.0158 | 0.7310 ± 0.0104 |
| pah | 0.9219 ± 0.0185 | 0.9318 ± 0.0156 | 0.7592 ± 0.0684 | 0.9345 ± 0.0228 | 0.6470 ± 0.0596 |

## Panel Tek Model Referansına Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0011 | +0.0054 | +0.0144 | +0.0044 | +0.0000 |
| kanser | -0.0019 | +0.0037 | +0.0020 | +0.0019 | -0.0042 |
| master | +0.0009 | -0.0019 | +0.0032 | +0.0011 | +0.0017 |
| pah | -0.0045 | -0.0014 | +0.0045 | +0.0025 | -0.0176 |

## OOF Threshold
| Veri seti | OOF best threshold | OOF best F1 | OOF F1@0.5 | OOF ROC-AUC | OOF PR-AUC |
|---|---:|---:|---:|---:|---:|
| cftr | 0.3495 | 0.9223 | 0.9198 | 0.8841 | 0.9704 |
| kanser | 0.3494 | 0.9117 | 0.9071 | 0.9092 | 0.9451 |
| master | 0.4088 | 0.8897 | 0.8865 | 0.8314 | 0.9173 |
| pah | 0.4577 | 0.9268 | 0.9219 | 0.7569 | 0.9347 |

## Dosyalar
- `model_params.json`: panel config, seed listesi, model parametreleri.
- `models/<dataset>/seed_*.cbm`: final seed ensemble modelleri.
- `preprocessors/*_preprocessor.json`: full-train preprocessing state.
- `results_summary.csv`: fold ortalama metrikleri.
- `comparison_to_single_panel.csv`: panel bazlı tek model referanslarına göre fark.
- `oof_thresholds.csv`: dataset bazlı OOF threshold önerileri.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: OOF ensemble ve seed olasılıkları.
- `feature_importance_top50.csv`: seed/fold ortalama feature importance.
