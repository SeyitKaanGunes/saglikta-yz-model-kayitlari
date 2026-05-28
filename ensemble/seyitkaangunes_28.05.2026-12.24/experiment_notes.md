# Pooled F1 panel selection - seyitkaangunes_28.05.2026-12.24

## Amaç
Şartnamedeki F1 formülü tek TP/FP/FN toplamı olarak yazıldığı için panel bazlı maksimum F1 yerine global/pooled F1'i doğrudan maksimize eden panel seçimlerini denemek.

Bu koşu yeni model eğitmez. Aday havuzu önceki ensemble OOF blend adaylarından gelir; her veri seti için bir blend seçilir.

Threshold policy: `best_f1_threshold`.

## Seçilen Panel Blendleri
| dataset | candidate_source                                                              | blend                                                                                                 | f1_best_f1_threshold | mcc_best_f1_threshold | balanced_accuracy_best_f1_threshold | fp_best_f1_threshold | fn_best_f1_threshold | tp_best_f1_threshold |
| ------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | -------------------- | --------------------- | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | ensemble\seyitkaangunes_28.05.2026-12.15\all_transformed_blend_candidates.csv | catboost_single_panel:0.50+catboost_seed_ensemble:0.15+xgboost:0.15+extratrees:0.15+randomforest:0.05 | 0.9468               | 0.6825                | 0.7802                              | 9                    | 1                    | 89                   |
| kanser  | ensemble\seyitkaangunes_28.05.2026-12.15\all_transformed_blend_candidates.csv | catboost_single_panel:0.55+xgboost:0.05+extratrees:0.20+randomforest:0.20                             | 0.9195               | 0.7212                | 0.8378                              | 34                   | 11                   | 257                  |
| master  | ensemble\seyitkaangunes_28.05.2026-12.20\all_local_refine_candidates.csv      | catboost_single_panel:0.53+catboost_seed_ensemble:0.07+xgboost:0.05+extratrees:0.19+randomforest:0.16 | 0.8949               | 0.5438                | 0.7267                              | 395                  | 89                   | 2060                 |
| pah     | ensemble\seyitkaangunes_28.05.2026-12.15\all_transformed_blend_candidates.csv | catboost_single_panel:0.15+catboost_seed_ensemble:0.05+xgboost:0.15+extratrees:0.05+randomforest:0.60 | 0.9356               | 0.5298                | 0.6935                              | 37                   | 5                    | 305                  |

## Pooled F1 Optimize Özet
| optimized_threshold_policy | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity | macro_f1 | macro_mcc | macro_balanced_accuracy |
| -------------------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- | -------- | --------- | ----------------------- |
| best_f1_threshold          | 510 | 475 | 106 | 2711 | 0.8472   | 0.7401            | 0.5709 | 0.9032 | 0.8509    | 0.9624 | 0.5178      | 0.9242   | 0.6193    | 0.7596                  |

## Standart Özetler
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn   | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | ---- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.6836         | 0.7543                  | 0.4271    | 0.7521   | 0.9461          | 0.6255       | 0.8831            | 851 | 134 | 1029 | 1788 | 0.6941   | 0.7493            | 0.4370 | 0.7546 | 0.9303    | 0.6347 | 0.8640      |
| best_f1_threshold  | 0.8790         | 0.7596                  | 0.6193    | 0.9242   | 0.8806          | 0.9726       | 0.5466            | 510 | 475 | 106  | 2711 | 0.8472   | 0.7401            | 0.5709 | 0.9032 | 0.8509    | 0.9624 | 0.5178      |
| best_mcc_threshold | 0.8790         | 0.7596                  | 0.6193    | 0.9242   | 0.8806          | 0.9726       | 0.5466            | 510 | 475 | 106  | 2711 | 0.8472   | 0.7401            | 0.5709 | 0.9032 | 0.8509    | 0.9624 | 0.5178      |

## Dosyalar
- `selected_panel_blends.csv`: pooled F1 için seçilen panel blendleri.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve label kolonları.
- `selected_summary.csv`: standart macro ve pooled metrikler.
- `pooled_f1_optimized_summary.csv`: optimize edilen threshold policy için global F1 özeti.
- `model_params.json`: aday kaynakları, aday sayısı ve optimizasyon ayarları.

## Not
Bu seçim OOF üzerinde yapıldığı için hidden testte iyimserlik riski taşır; amacı resmi metrik pooled hesaplanıyorsa daha doğru seçim politikası bulmaktır.
