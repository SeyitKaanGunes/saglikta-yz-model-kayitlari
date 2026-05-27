# CatBoost - seyitkaangunes_27.05.2026-22.38

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-22.38/`

## Preprocessing Varyantı
`drop_high_missing_clip_median_impute`: Drop columns with at least 90% missingness, clip numeric values, then median-impute numeric values; no indicators.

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
- Sayısal değerler train fold 0.5%-99.5% quantile sınırlarına kırpıldı.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9091 ± 0.0345 | 0.9328 ± 0.0133 | 0.8111 ± 0.0375 | 0.9407 ± 0.0245 | 0.6678 ± 0.0511 |
| kanser | 0.8677 ± 0.0277 | 0.9041 ± 0.0235 | 0.8953 ± 0.0450 | 0.9473 ± 0.0261 | 0.7798 ± 0.0373 |
| master | 0.8762 ± 0.0091 | 0.8861 ± 0.0071 | 0.7958 ± 0.0301 | 0.8967 ± 0.0163 | 0.7103 ± 0.0210 |
| pah | 0.9022 ± 0.0143 | 0.9127 ± 0.0130 | 0.7062 ± 0.0598 | 0.9166 ± 0.0181 | 0.5742 ± 0.0209 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | +0.0614 | -0.0040 | -0.0072 | -0.0065 | -0.0033 |
| kanser | +0.8317 | +0.0537 | +0.2510 | +0.1792 | +0.2747 |
| master | +0.5738 | +0.0285 | +0.1266 | +0.0668 | +0.1576 |
| pah | -0.0069 | +0.0066 | +0.0382 | +0.0097 | +0.0742 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
