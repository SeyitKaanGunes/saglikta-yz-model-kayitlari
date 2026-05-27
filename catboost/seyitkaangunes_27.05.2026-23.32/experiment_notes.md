# CatBoost - seyitkaangunes_27.05.2026-23.32

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-23.32/`

## Preprocessing Varyantı
`native`: CatBoost native NaN handling; categorical NA token only.

## Validation Missing Senaryosu
`mean_mode`: Before preprocessing validation folds, fill numeric NaNs with train-fold means and categorical NaNs with train-fold modes.

Baseline karşılaştırma dosyası: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\catboost\seyitkaangunes_18.05.2026-13.34\results_summary.csv`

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

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.5514 ± 0.2933 | 0.9068 ± 0.0332 | 0.7011 ± 0.1213 | 0.9074 ± 0.0435 | 0.5683 ± 0.1148 |
| kanser | 0.0218 ± 0.0199 | 0.8478 ± 0.0178 | 0.7011 ± 0.0218 | 0.8062 ± 0.0266 | 0.5014 ± 0.0086 |
| master | 0.3050 ± 0.0383 | 0.8512 ± 0.0053 | 0.6619 ± 0.0335 | 0.8379 ± 0.0152 | 0.5663 ± 0.0159 |
| pah | 0.9091 ± 0.0036 | 0.8980 ± 0.0070 | 0.6181 ± 0.0519 | 0.8864 ± 0.0292 | 0.5000 ± 0.0000 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.3744 | -0.0453 | -0.1867 | -0.0626 | -0.1550 |
| kanser | -0.8886 | -0.0787 | -0.2088 | -0.1423 | -0.3358 |
| master | -0.5699 | -0.0482 | -0.1962 | -0.0928 | -0.2148 |
| pah | -0.0072 | -0.0278 | -0.1513 | -0.0520 | -0.1630 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
