# CatBoost - seyitkaangunes_18.05.2026-14.04

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-14.04/`

## Preprocessing Varyantı
`row_missing_stats_native`: Add row-level missingness and numeric-summary features, keep native CatBoost NaN handling.

## Araştırma Notu
- CatBoost sayısal NaN değerleri native olarak işleyebilir ve varsayılan `nan_mode=Min` ile missing değerleri ayıran splitleri değerlendirebilir.
- CatBoost kategorik özelliklerde kendi categorical mekanizmasını kullanır; bu nedenle kategorikleri one-hot encode etmek yerine native categorical olarak vermek tercih edildi.
- Mean/median imputation ve missing indicator denemeleri fold içinde fit edildi; böylece validasyon fold'undan preprocessing istatistiği sızmadı.

## Veri Özeti
| Veri seti | Satır | Sütun | Label 0 | Label 1 | Eksik oranı | Final feature |
|---|---:|---:|---:|---:|---:|---:|
| master | 2931 | 353 | 782 | 2149 | 0.5494 | 367 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 | 367 |
| pah | 372 | 353 | 62 | 310 | 0.5430 | 367 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 | 367 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Satır bazlı eksik değer sayısı/oranı, numeric özet feature'ları, AA substitution ve CAT_3/4/5 tutarlılık feature'ları eklendi.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9137 ± 0.0301 | 0.9467 ± 0.0171 | 0.9122 ± 0.0678 | 0.9788 ± 0.0197 | 0.7122 ± 0.0794 |
| kanser | 0.9082 ± 0.0219 | 0.9279 ± 0.0264 | 0.9103 ± 0.0511 | 0.9470 ± 0.0357 | 0.8376 ± 0.0309 |
| master | 0.8743 ± 0.0045 | 0.8990 ± 0.0060 | 0.8573 ± 0.0147 | 0.9308 ± 0.0085 | 0.7811 ± 0.0108 |
| pah | 0.9207 ± 0.0225 | 0.9284 ± 0.0220 | 0.7882 ± 0.1023 | 0.9468 ± 0.0250 | 0.6793 ± 0.0802 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0120 | -0.0054 | +0.0244 | +0.0088 | -0.0111 |
| kanser | -0.0022 | +0.0014 | +0.0003 | -0.0014 | +0.0004 |
| master | -0.0006 | -0.0004 | -0.0008 | +0.0001 | -0.0001 |
| pah | +0.0045 | +0.0027 | +0.0189 | +0.0084 | +0.0164 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
