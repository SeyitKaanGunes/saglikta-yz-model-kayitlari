# CatBoost panel seed ensemble - alperen_03.06.2026-01.00

## Amaç
Panel bazlı seçilmiş en iyi CatBoost preprocessing/model ayarlarını seed ensemble olarak çalıştırmak ve OOF threshold değerlerini çıkarmak.

Kayıt konumu: `catboost/alperen_03.06.2026-01.00/`

## Ensemble
- Seeds: `42, 52, 62, 72, 82`
- Validation missing policy: `observed`
- Her fold içinde aynı train/validation bölünmesiyle her seed ayrı model eğitildi; validasyon olasılıkları ortalanarak metrikler hesaplandı.
- Final klasörde her veri seti için full train üzerinde eğitilmiş seed modelleri `.cbm` olarak kaydedildi.

## Panel Ayarları
| Veri seti | Variant | Drop threshold | CatBoost preset | Tek model referansı |
|---|---|---:|---|---|
| master | `rare_cat_drop_high_missing_row_missing_stats_native` | 0.90 | `baseline` | `seyitkaangunes_18.05.2026-14.47` |
| cftr | `drop_high_missing_row_missing_stats_native` | 0.90 | `baseline` | `seyitkaangunes_18.05.2026-14.40` |
| pah | `drop_high_missing_row_missing_stats_native` | 0.90 | `baseline` | `seyitkaangunes_18.05.2026-14.40` |
| kanser | `drop_high_missing_native` | 0.90 | `baseline` | `seyitkaangunes_18.05.2026-14.31` |

## CV Sonuçları
| Veri seti | F1@0.5 | En iyi fold eşiği F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9357 ± 0.0409 | 0.9473 ± 0.0171 | 0.8756 ± 0.1163 | 0.9670 ± 0.0352 | 0.7733 ± 0.1202 |
| kanser | 0.9099 ± 0.0293 | 0.9277 ± 0.0262 | 0.9126 ± 0.0542 | 0.9505 ± 0.0358 | 0.8418 ± 0.0445 |
| master | 0.8767 ± 0.0053 | 0.8998 ± 0.0038 | 0.8594 ± 0.0164 | 0.9324 ± 0.0096 | 0.7831 ± 0.0097 |
| pah | 0.9225 ± 0.0189 | 0.9347 ± 0.0238 | 0.7942 ± 0.0791 | 0.9441 ± 0.0259 | 0.6816 ± 0.0811 |

## Panel Tek Model Referansına Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | +0.0046 | -0.0096 | -0.0167 | -0.0049 | +0.0250 |
| kanser | -0.0035 | +0.0030 | +0.0028 | +0.0043 | -0.0060 |
| master | +0.0008 | -0.0016 | -0.0004 | +0.0006 | -0.0012 |
| pah | +0.0001 | +0.0043 | +0.0127 | +0.0016 | +0.0000 |

## OOF Threshold
| Veri seti | OOF best threshold | OOF best F1 | OOF F1@0.5 | OOF ROC-AUC | OOF PR-AUC |
|---|---:|---:|---:|---:|---:|
| cftr | 0.4015 | 0.9368 | 0.9355 | 0.8693 | 0.9600 |
| kanser | 0.3641 | 0.9153 | 0.9101 | 0.9098 | 0.9450 |
| master | 0.3250 | 0.8972 | 0.8767 | 0.8592 | 0.9321 |
| pah | 0.4576 | 0.9290 | 0.9224 | 0.7846 | 0.9425 |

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
- `pdr_panel_metrics.csv`: PDR için panel bazlı F1, MCC, PR-AUC, confusion matrix ve threshold özeti.
- `pdr_macro_pooled_summary.csv`: PDR için macro panel ve pooled metrik özeti.
- `pdr_decision_note.md`: modelin PDR/final açısından kısa karar yorumu.
