# CatBoost - seyitkaangunes_18.05.2026-13.58

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-13.58/`

## Preprocessing Varyantı
`mean_impute_indicators`: Numeric mean imputation plus binary missing indicators for numeric columns missing in the training fold.

## Araştırma Notu
- CatBoost sayısal NaN değerleri native olarak işleyebilir ve varsayılan `nan_mode=Min` ile missing değerleri ayıran splitleri değerlendirebilir.
- CatBoost kategorik özelliklerde kendi categorical mekanizmasını kullanır; bu nedenle kategorikleri one-hot encode etmek yerine native categorical olarak vermek tercih edildi.
- Mean/median imputation ve missing indicator denemeleri fold içinde fit edildi; böylece validasyon fold'undan preprocessing istatistiği sızmadı.

## Veri Özeti
| Veri seti | Satır | Sütun | Label 0 | Label 1 | Eksik oranı | Final feature |
|---|---:|---:|---:|---:|---:|---:|
| master | 2931 | 353 | 782 | 2149 | 0.5494 | 694 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 | 686 |
| pah | 372 | 353 | 62 | 310 | 0.5430 | 695 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 | 694 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Sayısal kolonlarda train fold ortalamasıyla imputation yapıldı.
- Train fold içinde eksik değer içeren sayısal kolonlar için binary missing indicator feature'ları eklendi.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9193 ± 0.0210 | 0.9494 ± 0.0242 | 0.9128 ± 0.0504 | 0.9789 ± 0.0148 | 0.7128 ± 0.0854 |
| kanser | 0.8971 ± 0.0357 | 0.9237 ± 0.0217 | 0.9093 ± 0.0562 | 0.9476 ± 0.0378 | 0.8195 ± 0.0561 |
| master | 0.8673 ± 0.0135 | 0.8977 ± 0.0018 | 0.8526 ± 0.0141 | 0.9263 ± 0.0125 | 0.7754 ± 0.0235 |
| pah | 0.9113 ± 0.0154 | 0.9277 ± 0.0145 | 0.7612 ± 0.0957 | 0.9296 ± 0.0391 | 0.6501 ± 0.0486 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0064 | -0.0027 | +0.0250 | +0.0089 | -0.0106 |
| kanser | -0.0133 | -0.0028 | -0.0007 | -0.0009 | -0.0178 |
| master | -0.0076 | -0.0017 | -0.0055 | -0.0045 | -0.0057 |
| pah | -0.0050 | +0.0020 | -0.0082 | -0.0089 | -0.0128 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
