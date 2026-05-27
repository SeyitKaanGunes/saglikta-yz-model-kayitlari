# CatBoost - seyitkaangunes_27.05.2026-22.16

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-22.16/`

## Preprocessing Varyantı
`clip_median_impute`: Clip numeric values to train-fold 0.5%-99.5% quantiles, then median-impute numeric values; no indicators.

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
- Sayısal kolonlarda train fold medyanıyla imputation yapıldı.
- Sayısal değerler train fold 0.5%-99.5% quantile sınırlarına kırpıldı.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9106 ± 0.0256 | 0.9404 ± 0.0230 | 0.8300 ± 0.0592 | 0.9465 ± 0.0305 | 0.6483 ± 0.0621 |
| kanser | 0.8852 ± 0.0272 | 0.9127 ± 0.0263 | 0.8938 ± 0.0508 | 0.9439 ± 0.0308 | 0.7950 ± 0.0500 |
| master | 0.8711 ± 0.0134 | 0.8839 ± 0.0050 | 0.7988 ± 0.0239 | 0.8993 ± 0.0160 | 0.7139 ± 0.0234 |
| pah | 0.9019 ± 0.0174 | 0.9148 ± 0.0127 | 0.7347 ± 0.0466 | 0.9281 ± 0.0169 | 0.5816 ± 0.0367 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | +0.0629 | +0.0037 | +0.0117 | -0.0007 | -0.0228 |
| kanser | +0.8492 | +0.0622 | +0.2495 | +0.1758 | +0.2898 |
| master | +0.5687 | +0.0263 | +0.1296 | +0.0693 | +0.1612 |
| pah | -0.0072 | +0.0087 | +0.0666 | +0.0212 | +0.0816 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
