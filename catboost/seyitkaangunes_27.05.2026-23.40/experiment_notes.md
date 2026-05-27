# CatBoost - seyitkaangunes_27.05.2026-23.40

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-23.40/`

## Preprocessing Varyantı
`drop_high_missing_mean_impute`: Drop columns at the configured missingness threshold, then mean-impute numeric values; no indicators.

## Validation Missing Senaryosu
`mean_mode`: Before preprocessing validation folds, fill numeric NaNs with train-fold means and categorical NaNs with train-fold modes.

Baseline karşılaştırma dosyası: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\catboost\seyitkaangunes_27.05.2026-23.14\results_summary.csv`

## Model Ayarı
CatBoost preset: `baseline`

```json
{
  "iterations": 300,
  "depth": 6,
  "learning_rate": 0.05,
  "loss_function": "Logloss",
  "eval_metric": "F1",
  "auto_class_weights": "Balanced",
  "random_seed": 42,
  "verbose": false,
  "allow_writing_files": false,
  "thread_count": -1
}
```

## Araştırma Notu
- CatBoost sayısal NaN değerleri native olarak işleyebilir ve varsayılan `nan_mode=Min` ile missing değerleri ayıran splitleri değerlendirebilir.
- CatBoost kategorik özelliklerde kendi categorical mekanizmasını kullanır; bu nedenle kategorikleri one-hot encode etmek yerine native categorical olarak vermek tercih edildi.
- Mean/median imputation ve missing indicator denemeleri fold içinde fit edildi; böylece validasyon fold'undan preprocessing istatistiği sızmadı.
- Testte missing değerlerin train ile aynı oranda gelmeyebileceği varsayımı için validation fold'u train fold istatistikleriyle missing'siz hale getiren ayrı senaryo eklendi.

## Veri Özeti
| Veri seti | Satır | Sütun | Label 0 | Label 1 | Eksik oranı | Final feature |
|---|---:|---:|---:|---:|---:|---:|
| master | 2931 | 353 | 782 | 2149 | 0.5494 | 350 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 | 350 |
| pah | 372 | 353 | 62 | 310 | 0.5430 | 332 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 | 350 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Sayısal kolonlarda train fold ortalamasıyla imputation yapıldı.
- Train fold içinde eksik oranı %95 ve üzeri olan kolonlar düşürüldü.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.9122 ± 0.0417 | 0.9562 ± 0.0311 | 0.9267 ± 0.0437 | 0.9828 ± 0.0102 | 0.7122 ± 0.0687 |
| kanser | 0.9092 ± 0.0359 | 0.9228 ± 0.0333 | 0.9120 ± 0.0497 | 0.9494 ± 0.0326 | 0.8354 ± 0.0701 |
| master | 0.8800 ± 0.0108 | 0.8889 ± 0.0102 | 0.8261 ± 0.0230 | 0.9134 ± 0.0139 | 0.7295 ± 0.0271 |
| pah | 0.9264 ± 0.0208 | 0.9332 ± 0.0108 | 0.7547 ± 0.0644 | 0.9320 ± 0.0215 | 0.6647 ± 0.0714 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| kanser | +0.0005 | +0.0025 | +0.0051 | +0.0016 | -0.0023 |
| master | -0.0010 | +0.0013 | -0.0037 | -0.0043 | +0.0010 |
| pah | -0.0000 | -0.0000 | +0.0000 | +0.0000 | +0.0000 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
