# CatBoost - seyitkaangunes_18.05.2026-13.44

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-13.44/`

## Preprocessing Varyantı
`median_impute`: Numeric median imputation fitted inside each training fold; no numeric missing indicators.

## Araştırma Notu
- CatBoost sayısal NaN değerleri native olarak işleyebilir ve varsayılan `nan_mode=Min` ile missing değerleri ayıran splitleri değerlendirebilir.
- CatBoost kategorik özelliklerde kendi categorical mekanizmasını kullanır; bu nedenle kategorikleri one-hot encode etmek yerine native categorical olarak vermek tercih edildi.
- Mean/median imputation ve missing indicator denemeleri fold içinde fit edildi; böylece validasyon fold'undan preprocessing istatistiği sızmadı.

## Veri Özeti
| Veri seti | Satır | Sütun | Label 0 | Label 1 | Eksik oranı | Final feature |
|---|---:|---:|---:|---:|---:|---:|
| master | 2931 | 353 | 782 | 2149 | 0.5494 | 351 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 | 351 |
| pah | 372 | 353 | 62 | 310 | 0.5430 | 351 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 | 351 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Sayısal kolonlarda train fold medyanıyla imputation yapıldı.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9106 ± 0.0256 | 0.9398 ± 0.0228 | 0.8300 ± 0.0592 | 0.9488 ± 0.0266 | 0.6483 ± 0.0621 |
| kanser | 0.9004 ± 0.0199 | 0.9176 ± 0.0248 | 0.8998 ± 0.0517 | 0.9415 ± 0.0373 | 0.8301 ± 0.0387 |
| master | 0.8721 ± 0.0076 | 0.8933 ± 0.0062 | 0.8499 ± 0.0207 | 0.9256 ± 0.0147 | 0.7722 ± 0.0176 |
| pah | 0.9039 ± 0.0217 | 0.9160 ± 0.0146 | 0.7513 ± 0.0747 | 0.9320 ± 0.0302 | 0.6171 ± 0.0569 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0151 | -0.0123 | -0.0578 | -0.0212 | -0.0750 |
| kanser | -0.0101 | -0.0089 | -0.0102 | -0.0070 | -0.0071 |
| master | -0.0029 | -0.0061 | -0.0082 | -0.0051 | -0.0089 |
| pah | -0.0123 | -0.0097 | -0.0180 | -0.0064 | -0.0459 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
