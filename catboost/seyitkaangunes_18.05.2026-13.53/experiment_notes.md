# CatBoost - seyitkaangunes_18.05.2026-13.53

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-13.53/`

## Preprocessing Varyantı
`median_impute_indicators`: Numeric median imputation plus binary missing indicators for numeric columns missing in the training fold.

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
- Sayısal kolonlarda train fold medyanıyla imputation yapıldı.
- Train fold içinde eksik değer içeren sayısal kolonlar için binary missing indicator feature'ları eklendi.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9088 ± 0.0249 | 0.9430 ± 0.0265 | 0.8844 ± 0.0666 | 0.9662 ± 0.0295 | 0.6872 ± 0.0841 |
| kanser | 0.8979 ± 0.0386 | 0.9243 ± 0.0252 | 0.9105 ± 0.0472 | 0.9483 ± 0.0335 | 0.8260 ± 0.0451 |
| master | 0.8693 ± 0.0100 | 0.8989 ± 0.0028 | 0.8535 ± 0.0167 | 0.9277 ± 0.0126 | 0.7725 ± 0.0200 |
| pah | 0.9085 ± 0.0138 | 0.9212 ± 0.0176 | 0.7763 ± 0.0767 | 0.9370 ± 0.0317 | 0.6348 ± 0.0500 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0169 | -0.0091 | -0.0033 | -0.0038 | -0.0361 |
| kanser | -0.0125 | -0.0022 | +0.0006 | -0.0002 | -0.0113 |
| master | -0.0056 | -0.0005 | -0.0046 | -0.0030 | -0.0086 |
| pah | -0.0078 | -0.0045 | +0.0069 | -0.0014 | -0.0282 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
