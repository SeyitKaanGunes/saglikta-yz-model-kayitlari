# CatBoost - seyitkaangunes_18.05.2026-14.53

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-14.53/`

## Preprocessing Varyantı
`row_missing_stats_clip_median_indicators`: Add row-level features, clip numeric values to train-fold 0.5%-99.5% quantiles, median-impute, and add missing indicators.

## Araştırma Notu
- CatBoost sayısal NaN değerleri native olarak işleyebilir ve varsayılan `nan_mode=Min` ile missing değerleri ayıran splitleri değerlendirebilir.
- CatBoost kategorik özelliklerde kendi categorical mekanizmasını kullanır; bu nedenle kategorikleri one-hot encode etmek yerine native categorical olarak vermek tercih edildi.
- Mean/median imputation ve missing indicator denemeleri fold içinde fit edildi; böylece validasyon fold'undan preprocessing istatistiği sızmadı.

## Veri Özeti
| Veri seti | Satır | Sütun | Label 0 | Label 1 | Eksik oranı | Final feature |
|---|---:|---:|---:|---:|---:|---:|
| master | 2931 | 353 | 782 | 2149 | 0.5494 | 713 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 | 702 |
| pah | 372 | 353 | 62 | 310 | 0.5430 | 714 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 | 713 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Train fold içinde eksik değer içeren sayısal kolonlar için binary missing indicator feature'ları eklendi.
- Satır bazlı eksik değer sayısı/oranı, numeric özet feature'ları, AA substitution ve CAT_3/4/5 tutarlılık feature'ları eklendi.
- Sayısal değerler train fold 0.5%-99.5% quantile sınırlarına kırpıldı.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9246 ± 0.0355 | 0.9476 ± 0.0246 | 0.8972 ± 0.0758 | 0.9755 ± 0.0204 | 0.7428 ± 0.0726 |
| kanser | 0.9074 ± 0.0302 | 0.9237 ± 0.0258 | 0.9120 ± 0.0535 | 0.9448 ± 0.0423 | 0.8422 ± 0.0399 |
| master | 0.8731 ± 0.0079 | 0.8997 ± 0.0049 | 0.8581 ± 0.0147 | 0.9300 ± 0.0082 | 0.7791 ± 0.0111 |
| pah | 0.9162 ± 0.0236 | 0.9295 ± 0.0212 | 0.8036 ± 0.0926 | 0.9496 ± 0.0286 | 0.6623 ± 0.0850 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0011 | -0.0045 | +0.0094 | +0.0055 | +0.0194 |
| kanser | -0.0031 | -0.0028 | +0.0021 | -0.0037 | +0.0050 |
| master | -0.0018 | +0.0003 | +0.0001 | -0.0007 | -0.0020 |
| pah | -0.0001 | +0.0038 | +0.0343 | +0.0112 | -0.0006 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
