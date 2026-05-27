# CatBoost - seyitkaangunes_27.05.2026-23.44

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-23.44/`

## Preprocessing Varyantı
`drop_high_missing_mean_impute`: Drop columns at the configured missingness threshold, then mean-impute numeric values; no indicators.

## Validation Missing Senaryosu
`mean_mode`: Before preprocessing validation folds, fill numeric NaNs with train-fold means and categorical NaNs with train-fold modes.

Baseline karşılaştırma dosyası: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\catboost\seyitkaangunes_27.05.2026-23.14\results_summary.csv`

## Model Ayarı
CatBoost preset: `shallow_regularized`

```json
{
  "iterations": 600,
  "depth": 4,
  "learning_rate": 0.03,
  "loss_function": "Logloss",
  "eval_metric": "F1",
  "auto_class_weights": "Balanced",
  "random_seed": 42,
  "verbose": false,
  "allow_writing_files": false,
  "thread_count": -1,
  "l2_leaf_reg": 7,
  "random_strength": 2,
  "bagging_temperature": 1.0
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
| master | 2931 | 353 | 782 | 2149 | 0.5494 | 338 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 | 350 |
| pah | 372 | 353 | 62 | 310 | 0.5430 | 332 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 | 350 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Sayısal kolonlarda train fold ortalamasıyla imputation yapıldı.
- Train fold içinde eksik oranı %90 ve üzeri olan kolonlar düşürüldü.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
| cftr | 0.8909 ± 0.0520 | 0.9465 ± 0.0186 | 0.8950 ± 0.0750 | 0.9738 ± 0.0205 | 0.6367 ± 0.1069 |
| kanser | 0.8926 ± 0.0284 | 0.9152 ± 0.0245 | 0.9044 ± 0.0486 | 0.9476 ± 0.0290 | 0.8204 ± 0.0518 |
| master | 0.8729 ± 0.0124 | 0.8848 ± 0.0047 | 0.8186 ± 0.0220 | 0.9108 ± 0.0154 | 0.7275 ± 0.0239 |
| pah | 0.9126 ± 0.0189 | 0.9253 ± 0.0153 | 0.7553 ± 0.0687 | 0.9304 ± 0.0276 | 0.6591 ± 0.0652 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0213 | -0.0097 | -0.0317 | -0.0090 | -0.0756 |
| kanser | -0.0161 | -0.0051 | -0.0025 | -0.0002 | -0.0173 |
| master | -0.0081 | -0.0029 | -0.0112 | -0.0069 | -0.0010 |
| pah | -0.0138 | -0.0079 | +0.0006 | -0.0016 | -0.0055 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
