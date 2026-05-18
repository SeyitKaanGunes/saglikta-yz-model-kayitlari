# CatBoost - seyitkaangunes_18.05.2026-14.47

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-14.47/`

## Preprocessing Varyantı
`rare_cat_drop_high_missing_row_missing_stats_native`: Group rare categorical levels, drop columns with at least 90% missingness, add row-level features, then use native CatBoost NaN handling.

## Araştırma Notu
- CatBoost sayısal NaN değerleri native olarak işleyebilir ve varsayılan `nan_mode=Min` ile missing değerleri ayıran splitleri değerlendirebilir.
- CatBoost kategorik özelliklerde kendi categorical mekanizmasını kullanır; bu nedenle kategorikleri one-hot encode etmek yerine native categorical olarak vermek tercih edildi.
- Mean/median imputation ve missing indicator denemeleri fold içinde fit edildi; böylece validasyon fold'undan preprocessing istatistiği sızmadı.

## Veri Özeti
| Veri seti | Satır | Sütun | Label 0 | Label 1 | Eksik oranı | Final feature |
|---|---:|---:|---:|---:|---:|---:|
| master | 2931 | 353 | 782 | 2149 | 0.5494 | 354 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 | 366 |
| pah | 372 | 353 | 62 | 310 | 0.5430 | 348 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 | 366 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Train fold içinde eksik oranı %90 ve üzeri olan kolonlar düşürüldü.
- Satır bazlı eksik değer sayısı/oranı, numeric özet feature'ları, AA substitution ve CAT_3/4/5 tutarlılık feature'ları eklendi.
- Train fold içinde 5'ten az görülen kategorik seviyeler `__RARE__` altında toplandı.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9249 ± 0.0216 | 0.9371 ± 0.0128 | 0.8761 ± 0.0637 | 0.9682 ± 0.0217 | 0.7428 ± 0.0648 |
| kanser | 0.9059 ± 0.0265 | 0.9265 ± 0.0265 | 0.9141 ± 0.0506 | 0.9505 ± 0.0351 | 0.8381 ± 0.0386 |
| master | 0.8760 ± 0.0067 | 0.9013 ± 0.0071 | 0.8598 ± 0.0194 | 0.9318 ± 0.0124 | 0.7843 ± 0.0109 |
| pah | 0.9221 ± 0.0202 | 0.9314 ± 0.0229 | 0.7986 ± 0.0796 | 0.9460 ± 0.0224 | 0.6877 ± 0.0810 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0008 | -0.0151 | -0.0117 | -0.0018 | +0.0194 |
| kanser | -0.0046 | +0.0001 | +0.0041 | +0.0020 | +0.0009 |
| master | +0.0010 | +0.0019 | +0.0017 | +0.0011 | +0.0032 |
| pah | +0.0059 | +0.0057 | +0.0292 | +0.0076 | +0.0247 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
