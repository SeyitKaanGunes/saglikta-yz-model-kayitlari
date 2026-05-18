# CatBoost - seyitkaangunes_18.05.2026-14.40

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-14.40/`

## Preprocessing Varyantı
`drop_high_missing_row_missing_stats_native`: Drop columns with at least 90% missingness, add row-level missingness/numeric-summary features, then use native CatBoost NaN handling.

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

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9311 ± 0.0293 | 0.9569 ± 0.0216 | 0.8922 ± 0.1008 | 0.9719 ± 0.0294 | 0.7483 ± 0.1340 |
| kanser | 0.9086 ± 0.0276 | 0.9245 ± 0.0273 | 0.9137 ± 0.0522 | 0.9494 ± 0.0382 | 0.8353 ± 0.0415 |
| master | 0.8723 ± 0.0071 | 0.8994 ± 0.0041 | 0.8539 ± 0.0195 | 0.9257 ± 0.0124 | 0.7811 ± 0.0171 |
| pah | 0.9224 ± 0.0253 | 0.9304 ± 0.0264 | 0.7815 ± 0.0856 | 0.9424 ± 0.0299 | 0.6816 ± 0.0877 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | +0.0054 | +0.0048 | +0.0044 | +0.0019 | +0.0250 |
| kanser | -0.0019 | -0.0019 | +0.0038 | +0.0009 | -0.0019 |
| master | -0.0027 | +0.0000 | -0.0041 | -0.0050 | -0.0000 |
| pah | +0.0062 | +0.0047 | +0.0122 | +0.0040 | +0.0186 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
