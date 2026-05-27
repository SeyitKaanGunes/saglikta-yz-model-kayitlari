# CatBoost - seyitkaangunes_27.05.2026-23.46

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-23.46/`

## Preprocessing Varyantı
`drop_high_missing_mean_impute`: Drop columns at the configured missingness threshold, then mean-impute numeric values; no indicators.

## Validation Missing Senaryosu
`mean_mode`: Before preprocessing validation folds, fill numeric NaNs with train-fold means and categorical NaNs with train-fold modes.

Baseline karşılaştırma dosyası: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\catboost\seyitkaangunes_27.05.2026-23.14\results_summary.csv`

## Model Ayarı
CatBoost preset: `sqrt_balanced`

```json
{
  "iterations": 600,
  "depth": 6,
  "learning_rate": 0.03,
  "loss_function": "Logloss",
  "eval_metric": "F1",
  "auto_class_weights": "SqrtBalanced",
  "random_seed": 42,
  "verbose": false,
  "allow_writing_files": false,
  "thread_count": -1,
  "l2_leaf_reg": 5,
  "random_strength": 1,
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
| cftr | 0.9181 ± 0.0187 | 0.9425 ± 0.0109 | 0.8906 ± 0.0600 | 0.9730 ± 0.0177 | 0.6394 ± 0.1271 |
| kanser | 0.9079 ± 0.0280 | 0.9191 ± 0.0227 | 0.9124 ± 0.0475 | 0.9492 ± 0.0323 | 0.8243 ± 0.0426 |
| master | 0.8829 ± 0.0092 | 0.8861 ± 0.0089 | 0.8223 ± 0.0211 | 0.9145 ± 0.0133 | 0.7003 ± 0.0181 |
| pah | 0.9173 ± 0.0199 | 0.9244 ± 0.0144 | 0.7671 ± 0.0547 | 0.9344 ± 0.0299 | 0.5881 ± 0.0701 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | +0.0059 | -0.0136 | -0.0361 | -0.0098 | -0.0728 |
| kanser | -0.0008 | -0.0011 | +0.0056 | +0.0013 | -0.0134 |
| master | +0.0019 | -0.0016 | -0.0075 | -0.0032 | -0.0282 |
| pah | -0.0091 | -0.0087 | +0.0124 | +0.0023 | -0.0766 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
