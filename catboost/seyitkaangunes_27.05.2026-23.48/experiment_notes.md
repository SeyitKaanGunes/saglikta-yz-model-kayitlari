# CatBoost - seyitkaangunes_27.05.2026-23.48

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-23.48/`

## Preprocessing Varyantı
`drop_high_missing_mean_impute`: Drop columns at the configured missingness threshold, then mean-impute numeric values; no indicators.

## Validation Missing Senaryosu
`mean_mode`: Before preprocessing validation folds, fill numeric NaNs with train-fold means and categorical NaNs with train-fold modes.

Baseline karşılaştırma dosyası: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\catboost\seyitkaangunes_27.05.2026-23.14\results_summary.csv`

## Model Ayarı
CatBoost preset: `deeper_regularized`

```json
{
  "iterations": 600,
  "depth": 7,
  "learning_rate": 0.03,
  "loss_function": "Logloss",
  "eval_metric": "F1",
  "auto_class_weights": "Balanced",
  "random_seed": 42,
  "verbose": false,
  "allow_writing_files": false,
  "thread_count": -1,
  "l2_leaf_reg": 7,
  "random_strength": 1,
  "bagging_temperature": 0.5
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
| cftr | 0.9049 ± 0.0307 | 0.9468 ± 0.0191 | 0.9089 ± 0.0325 | 0.9787 ± 0.0068 | 0.6428 ± 0.1470 |
| kanser | 0.9018 ± 0.0385 | 0.9228 ± 0.0260 | 0.9110 ± 0.0557 | 0.9498 ± 0.0361 | 0.8209 ± 0.0676 |
| master | 0.8856 ± 0.0077 | 0.8926 ± 0.0045 | 0.8292 ± 0.0203 | 0.9165 ± 0.0157 | 0.7293 ± 0.0130 |
| pah | 0.9252 ± 0.0147 | 0.9289 ± 0.0169 | 0.7589 ± 0.0623 | 0.9336 ± 0.0205 | 0.6496 ± 0.0547 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | -0.0073 | -0.0094 | -0.0178 | -0.0041 | -0.0694 |
| kanser | -0.0069 | +0.0025 | +0.0041 | +0.0019 | -0.0167 |
| master | +0.0046 | +0.0050 | -0.0006 | -0.0012 | +0.0007 |
| pah | -0.0012 | -0.0043 | +0.0041 | +0.0016 | -0.0151 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
