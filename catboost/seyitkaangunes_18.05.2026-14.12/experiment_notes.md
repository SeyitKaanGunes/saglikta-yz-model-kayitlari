# CatBoost - seyitkaangunes_18.05.2026-14.12

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-14.12/`

## Preprocessing Varyantı
`row_missing_stats_median_indicators`: Add row-level missingness/numeric-summary features, median-impute numeric values, and add missing indicators.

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

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9246 ± 0.0355 | 0.9476 ± 0.0246 | 0.8972 ± 0.0758 | 0.9755 ± 0.0204 | 0.7428 ± 0.0726 |
| kanser | 0.9093 ± 0.0184 | 0.9243 ± 0.0239 | 0.9125 ± 0.0532 | 0.9483 ± 0.0381 | 0.8463 ± 0.0311 |
| master | 0.8724 ± 0.0028 | 0.8991 ± 0.0052 | 0.8576 ± 0.0136 | 0.9312 ± 0.0064 | 0.7780 ± 0.0095 |
| pah | 0.9213 ± 0.0258 | 0.9301 ± 0.0208 | 0.7899 ± 0.0792 | 0.9442 ± 0.0241 | 0.6672 ± 0.0894 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0011 | -0.0045 | +0.0094 | +0.0055 | +0.0194 |
| kanser | -0.0012 | -0.0022 | +0.0025 | -0.0002 | +0.0091 |
| master | -0.0025 | -0.0003 | -0.0005 | +0.0005 | -0.0031 |
| pah | +0.0050 | +0.0043 | +0.0206 | +0.0057 | +0.0042 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
