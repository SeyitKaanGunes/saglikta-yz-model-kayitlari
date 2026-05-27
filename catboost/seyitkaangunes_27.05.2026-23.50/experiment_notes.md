# CatBoost - seyitkaangunes_27.05.2026-23.50

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/seyitkaangunes_27.05.2026-23.50/`

## Preprocessing Varyantı
`drop_high_missing_mean_impute`: Drop columns at the configured missingness threshold, then mean-impute numeric values; no indicators.

## Validation Missing Senaryosu
`mean_mode`: Before preprocessing validation folds, fill numeric NaNs with train-fold means and categorical NaNs with train-fold modes.

Baseline karşılaştırma dosyası: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\catboost\seyitkaangunes_27.05.2026-23.14\results_summary.csv`

## Model Ayarı
CatBoost preset: `conservative`

```json
{
  "iterations": 800,
  "depth": 5,
  "learning_rate": 0.025,
  "loss_function": "Logloss",
  "eval_metric": "F1",
  "auto_class_weights": "Balanced",
  "random_seed": 42,
  "verbose": false,
  "allow_writing_files": false,
  "thread_count": -1,
  "l2_leaf_reg": 10,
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
| cftr | 0.9130 ± 0.0376 | 0.9476 ± 0.0176 | 0.9061 ± 0.0437 | 0.9775 ± 0.0117 | 0.6928 ± 0.0663 |
| kanser | 0.9029 ± 0.0273 | 0.9209 ± 0.0231 | 0.9123 ± 0.0495 | 0.9476 ± 0.0368 | 0.8274 ± 0.0449 |
| master | 0.8760 ± 0.0105 | 0.8902 ± 0.0071 | 0.8248 ± 0.0172 | 0.9129 ± 0.0149 | 0.7253 ± 0.0136 |
| pah | 0.9196 ± 0.0183 | 0.9285 ± 0.0191 | 0.7557 ± 0.0757 | 0.9325 ± 0.0262 | 0.6582 ± 0.0637 |

## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
| cftr | +0.0008 | -0.0085 | -0.0206 | -0.0053 | -0.0194 |
| kanser | -0.0058 | +0.0007 | +0.0054 | -0.0002 | -0.0103 |
| master | -0.0050 | +0.0026 | -0.0050 | -0.0047 | -0.0032 |
| pah | -0.0067 | -0.0047 | +0.0010 | +0.0005 | -0.0065 |

## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
