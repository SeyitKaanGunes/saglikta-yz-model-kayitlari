# CatBoost - seyitkaangunes_27.05.2026-22.27

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-22.27/`

## Preprocessing Varyantı
`drop_high_missing_median_impute`: Drop columns with at least 90% missingness, then median-impute numeric values; no indicators.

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
| master | 2931 | 353 | 782 | 2149 | 0.5494 | 338 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 | 350 |
| pah | 372 | 353 | 62 | 310 | 0.5430 | 332 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 | 350 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Sayısal kolonlarda train fold medyanıyla imputation yapıldı.
- Train fold içinde eksik oranı %90 ve üzeri olan kolonlar düşürüldü.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9091 ± 0.0345 | 0.9328 ± 0.0133 | 0.8111 ± 0.0375 | 0.9407 ± 0.0245 | 0.6678 ± 0.0511 |
| kanser | 0.8905 ± 0.0208 | 0.9054 ± 0.0205 | 0.8955 ± 0.0510 | 0.9433 ± 0.0325 | 0.8051 ± 0.0462 |
| master | 0.8794 ± 0.0103 | 0.8847 ± 0.0089 | 0.7969 ± 0.0336 | 0.8995 ± 0.0195 | 0.7171 ± 0.0212 |
| pah | 0.8988 ± 0.0228 | 0.9177 ± 0.0105 | 0.7165 ± 0.0443 | 0.9203 ± 0.0182 | 0.5703 ± 0.0500 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | +0.0614 | -0.0040 | -0.0072 | -0.0065 | -0.0033 |
| kanser | +0.8545 | +0.0549 | +0.2512 | +0.1752 | +0.2999 |
| master | +0.5770 | +0.0271 | +0.1277 | +0.0695 | +0.1643 |
| pah | -0.0103 | +0.0115 | +0.0485 | +0.0134 | +0.0703 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
