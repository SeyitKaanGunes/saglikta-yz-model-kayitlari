# CatBoost - seyitkaangunes_27.05.2026-21.55

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-21.55/`

## Preprocessing Varyantı
`native`: CatBoost native NaN handling; categorical NA token only.

## Validation Missing Senaryosu
`median_mode`: Before preprocessing validation folds, fill numeric NaNs with train-fold medians and categorical NaNs with train-fold modes.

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
| cftr | 0.8477 ± 0.0695 | 0.9368 ± 0.0224 | 0.8183 ± 0.1038 | 0.9472 ± 0.0459 | 0.6711 ± 0.1015 |
| kanser | 0.0360 ± 0.0360 | 0.8505 ± 0.0289 | 0.6443 ± 0.0599 | 0.7681 ± 0.0550 | 0.5052 ± 0.0132 |
| master | 0.3024 ± 0.0646 | 0.8576 ± 0.0066 | 0.6692 ± 0.0218 | 0.8299 ± 0.0138 | 0.5527 ± 0.0231 |
| pah | 0.9091 ± 0.0036 | 0.9061 ± 0.0040 | 0.6680 ± 0.0358 | 0.9069 ± 0.0157 | 0.5000 ± 0.0000 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0780 | -0.0154 | -0.0694 | -0.0228 | -0.0522 |
| kanser | -0.8745 | -0.0760 | -0.2656 | -0.1804 | -0.3321 |
| master | -0.5726 | -0.0417 | -0.1889 | -0.1008 | -0.2284 |
| pah | -0.0072 | -0.0196 | -0.1013 | -0.0316 | -0.1630 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
