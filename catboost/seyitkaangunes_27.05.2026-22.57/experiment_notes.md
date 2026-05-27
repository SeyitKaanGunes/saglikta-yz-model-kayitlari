# CatBoost - seyitkaangunes_27.05.2026-22.57

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-22.57/`

## Preprocessing Varyantı
`mean_impute`: Numeric mean imputation fitted inside each training fold; no numeric missing indicators.

## Validation Missing Senaryosu
`median_mode`: Before preprocessing validation folds, fill numeric NaNs with train-fold medians and categorical NaNs with train-fold modes.

Baseline karşılaştırma dosyası: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\catboost\seyitkaangunes_27.05.2026-21.55\results_summary.csv`

## Araştırma Notu
- CatBoost sayısal NaN değerleri native olarak işleyebilir ve varsayılan `nan_mode=Min` ile missing değerleri ayıran splitleri değerlendirebilir.
- CatBoost kategorik özelliklerde kendi categorical mekanizmasını kullanır; bu nedenle kategorikleri one-hot encode etmek yerine native categorical olarak vermek tercih edildi.
- Mean/median imputation ve missing indicator denemeleri fold içinde fit edildi; böylece validasyon fold'undan preprocessing istatistiği sızmadı.
- Testte missing değerlerin train ile aynı oranda gelmeyebileceği varsayımı için validation fold'u train fold istatistikleriyle missing'siz hale getiren ayrı senaryo eklendi.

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
| cftr | 0.9075 ± 0.0278 | 0.9330 ± 0.0213 | 0.7478 ± 0.0950 | 0.9271 ± 0.0267 | 0.6139 ± 0.1130 |
| kanser | 0.0416 ± 0.0380 | 0.8324 ± 0.0264 | 0.6348 ± 0.0317 | 0.7643 ± 0.0370 | 0.4861 ± 0.0117 |
| master | 0.4109 ± 0.0832 | 0.8574 ± 0.0073 | 0.6779 ± 0.0294 | 0.8367 ± 0.0137 | 0.5780 ± 0.0205 |
| pah | 0.9091 ± 0.0036 | 0.8976 ± 0.0092 | 0.6192 ± 0.0481 | 0.8964 ± 0.0209 | 0.5000 ± 0.0000 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | +0.0598 | -0.0037 | -0.0706 | -0.0201 | -0.0572 |
| kanser | +0.0056 | -0.0180 | -0.0096 | -0.0038 | -0.0191 |
| master | +0.1086 | -0.0002 | +0.0087 | +0.0068 | +0.0253 |
| pah | +0.0000 | -0.0085 | -0.0488 | -0.0105 | +0.0000 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
