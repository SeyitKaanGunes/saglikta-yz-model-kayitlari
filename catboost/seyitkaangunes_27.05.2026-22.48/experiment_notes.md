# CatBoost - seyitkaangunes_27.05.2026-22.48

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-22.48/`

## Preprocessing Varyantı
`drop_high_missing_row_missing_stats_native`: Drop columns with at least 90% missingness, add row-level missingness/numeric-summary features, then use native CatBoost NaN handling.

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
| master | 2931 | 353 | 782 | 2149 | 0.5494 | 354 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 | 366 |
| pah | 372 | 353 | 62 | 310 | 0.5430 | 348 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 | 366 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Train fold içinde eksik oranı %90 ve üzeri olan kolonlar düşürüldü.
- Satır bazlı eksik değer sayısı/oranı, numeric özet feature'ları, AA substitution ve CAT_3/4/5 tutarlılık feature'ları eklendi.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.8038 ± 0.0931 | 0.9322 ± 0.0294 | 0.7911 ± 0.0649 | 0.9361 ± 0.0394 | 0.6822 ± 0.0814 |
| kanser | 0.0429 ± 0.0146 | 0.8547 ± 0.0241 | 0.6215 ± 0.0305 | 0.7449 ± 0.0509 | 0.4945 ± 0.0144 |
| master | 0.4401 ± 0.1488 | 0.8592 ± 0.0048 | 0.6908 ± 0.0266 | 0.8421 ± 0.0155 | 0.5836 ± 0.0371 |
| pah | 0.9091 ± 0.0036 | 0.9056 ± 0.0034 | 0.6179 ± 0.0744 | 0.8805 ± 0.0438 | 0.5000 ± 0.0000 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0439 | -0.0045 | -0.0272 | -0.0111 | +0.0111 |
| kanser | +0.0069 | +0.0042 | -0.0228 | -0.0232 | -0.0106 |
| master | +0.1378 | +0.0015 | +0.0216 | +0.0122 | +0.0309 |
| pah | +0.0000 | -0.0006 | -0.0501 | -0.0264 | +0.0000 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
