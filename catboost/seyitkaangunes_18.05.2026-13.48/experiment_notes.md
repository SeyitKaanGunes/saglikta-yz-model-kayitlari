# CatBoost - seyitkaangunes_18.05.2026-13.48

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-13.48/`

## Preprocessing Varyantı
`mean_impute`: Numeric mean imputation fitted inside each training fold; no numeric missing indicators.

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
- Sayısal kolonlarda train fold ortalamasıyla imputation yapıldı.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9056 ± 0.0279 | 0.9351 ± 0.0169 | 0.8772 ± 0.0596 | 0.9697 ± 0.0181 | 0.6478 ± 0.1323 |
| kanser | 0.8913 ± 0.0347 | 0.9157 ± 0.0205 | 0.9113 ± 0.0515 | 0.9493 ± 0.0360 | 0.8116 ± 0.0474 |
| master | 0.8682 ± 0.0081 | 0.8959 ± 0.0039 | 0.8457 ± 0.0146 | 0.9219 ± 0.0106 | 0.7679 ± 0.0106 |
| pah | 0.9199 ± 0.0185 | 0.9300 ± 0.0189 | 0.7642 ± 0.0902 | 0.9313 ± 0.0328 | 0.6589 ± 0.0842 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0201 | -0.0171 | -0.0106 | -0.0003 | -0.0756 |
| kanser | -0.0192 | -0.0107 | +0.0013 | +0.0008 | -0.0256 |
| master | -0.0068 | -0.0035 | -0.0124 | -0.0088 | -0.0133 |
| pah | +0.0036 | +0.0042 | -0.0052 | -0.0071 | -0.0041 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
