# CatBoost - seyitkaangunes_18.05.2026-14.31

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-14.31/`

## Preprocessing Varyantı
`drop_high_missing_native`: Drop columns with at least 90% missingness in the training fold, then use native CatBoost NaN handling.

## Araştırma Notu
- CatBoost sayısal NaN değerleri native olarak işleyebilir ve varsayılan `nan_mode=Min` ile missing değerleri ayıran splitleri değerlendirebilir.
- CatBoost kategorik özelliklerde kendi categorical mekanizmasını kullanır; bu nedenle kategorikleri one-hot encode etmek yerine native categorical olarak vermek tercih edildi.
- Mean/median imputation ve missing indicator denemeleri fold içinde fit edildi; böylece validasyon fold'undan preprocessing istatistiği sızmadı.

## Veri Özeti
| Veri seti | Satır | Sütun | Label 0 | Label 1 | Eksik oranı | Final feature |
|---|---:|---:|---:|---:|---:|---:|
| master | 2931 | 353 | 782 | 2149 | 0.5494 | 338 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 | 350 |
| pah | 372 | 353 | 62 | 310 | 0.5430 | 332 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 | 350 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Train fold içinde eksik oranı %90 ve üzeri olan kolonlar düşürüldü.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9143 ± 0.0467 | 0.9455 ± 0.0173 | 0.8706 ± 0.1020 | 0.9669 ± 0.0303 | 0.6928 ± 0.1026 |
| kanser | 0.9135 ± 0.0363 | 0.9247 ± 0.0304 | 0.9098 ± 0.0580 | 0.9462 ± 0.0419 | 0.8478 ± 0.0542 |
| master | 0.8729 ± 0.0061 | 0.8968 ± 0.0059 | 0.8560 ± 0.0144 | 0.9310 ± 0.0089 | 0.7826 ± 0.0158 |
| pah | 0.9204 ± 0.0234 | 0.9324 ± 0.0238 | 0.7959 ± 0.0866 | 0.9455 ± 0.0287 | 0.6928 ± 0.1000 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0114 | -0.0066 | -0.0172 | -0.0031 | -0.0306 |
| kanser | +0.0030 | -0.0018 | -0.0001 | -0.0023 | +0.0106 |
| master | -0.0020 | -0.0026 | -0.0020 | +0.0003 | +0.0014 |
| pah | +0.0041 | +0.0066 | +0.0266 | +0.0070 | +0.0298 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
