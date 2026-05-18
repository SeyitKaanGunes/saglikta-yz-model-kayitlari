# CatBoost - seyitkaangunes_18.05.2026-14.22

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-14.22/`

## Preprocessing Varyantı
`rare_cat_row_missing_stats_native`: Group rare categorical levels inside each training fold, add row-level features, and keep native CatBoost NaN handling.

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
- Train fold içinde 5'ten az görülen kategorik seviyeler `__RARE__` altında toplandı.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9249 ± 0.0216 | 0.9473 ± 0.0242 | 0.8817 ± 0.0973 | 0.9704 ± 0.0278 | 0.7428 ± 0.0648 |
| kanser | 0.9061 ± 0.0207 | 0.9245 ± 0.0275 | 0.9097 ± 0.0549 | 0.9460 ± 0.0398 | 0.8381 ± 0.0373 |
| master | 0.8749 ± 0.0052 | 0.8991 ± 0.0061 | 0.8564 ± 0.0154 | 0.9309 ± 0.0090 | 0.7834 ± 0.0121 |
| pah | 0.9175 ± 0.0223 | 0.9326 ± 0.0250 | 0.7894 ± 0.0825 | 0.9436 ± 0.0250 | 0.6700 ± 0.0733 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0008 | -0.0049 | -0.0061 | +0.0004 | +0.0194 |
| kanser | -0.0043 | -0.0019 | -0.0003 | -0.0025 | +0.0009 |
| master | -0.0000 | -0.0003 | -0.0016 | +0.0002 | +0.0023 |
| pah | +0.0013 | +0.0068 | +0.0200 | +0.0052 | +0.0071 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
