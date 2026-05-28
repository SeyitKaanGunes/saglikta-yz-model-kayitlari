# Pooled F1 panel selection - seyitkaangunes_28.05.2026-12.07

## Amaç
Şartnamedeki F1 formülü tek TP/FP/FN toplamı olarak yazıldığı için panel bazlı maksimum F1 yerine global/pooled F1'i doğrudan maksimize eden panel seçimlerini denemek.

Bu koşu yeni model eğitmez. Aday havuzu önceki ensemble OOF blend adaylarından gelir; her veri seti için bir blend seçilir.

Threshold policy: `best_mcc_threshold`.

## Seçilen Panel Blendleri
| dataset | candidate_source                                                         | blend                                                                                 | f1_best_mcc_threshold | mcc_best_mcc_threshold | balanced_accuracy_best_mcc_threshold | fp_best_mcc_threshold | fn_best_mcc_threshold | tp_best_mcc_threshold |
| ------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- | --------------------- | ---------------------- | ------------------------------------ | --------------------- | --------------------- | --------------------- |
| cftr    | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv   | catboost_seed_ensemble:0.35+xgboost:0.10+extratrees:0.45+randomforest:0.10            | 0.9468                | 0.6825                 | 0.7802                               | 9                     | 1                     | 89                    |
| kanser  | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv   | catboost_single_panel:0.20+xgboost:0.15+extratrees:0.30+randomforest:0.35             | 0.9192                | 0.7212                 | 0.8401                               | 33                    | 12                    | 256                   |
| master  | ensemble\seyitkaangunes_28.05.2026-12.01\all_local_refine_candidates.csv | catboost_single_panel:0.42+catboost_seed_ensemble:0.13+xgboost:0.21+extratrees:0.24   | 0.8953                | 0.5459                 | 0.7276                               | 394                   | 88                    | 2061                  |
| pah     | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv   | catboost_single_panel:0.25+catboost_seed_ensemble:0.15+xgboost:0.10+randomforest:0.50 | 0.9315                | 0.4850                 | 0.6629                               | 41                    | 4                     | 306                   |

## Pooled F1 Optimize Özet
| optimized_threshold_policy | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity | macro_f1 | macro_mcc | macro_balanced_accuracy |
| -------------------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- | -------- | --------- | ----------------------- |
| best_mcc_threshold         | 508 | 477 | 105 | 2712 | 0.8469   | 0.7392            | 0.5700 | 0.9031 | 0.8504    | 0.9627 | 0.5157      | 0.9232   | 0.6086    | 0.7527                  |

## Standart Özetler
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8532         | 0.7064                  | 0.5080    | 0.9086   | 0.8649          | 0.9578       | 0.4550            | 549 | 436 | 184 | 2633 | 0.8369   | 0.7460            | 0.5465 | 0.8947 | 0.8579    | 0.9347 | 0.5574      |
| best_f1_threshold  | 0.8771         | 0.7527                  | 0.6086    | 0.9232   | 0.8788          | 0.9726       | 0.5328            | 508 | 477 | 105 | 2712 | 0.8469   | 0.7392            | 0.5700 | 0.9031 | 0.8504    | 0.9627 | 0.5157      |
| best_mcc_threshold | 0.8771         | 0.7527                  | 0.6086    | 0.9232   | 0.8788          | 0.9726       | 0.5328            | 508 | 477 | 105 | 2712 | 0.8469   | 0.7392            | 0.5700 | 0.9031 | 0.8504    | 0.9627 | 0.5157      |

## Dosyalar
- `candidate_pool.csv`: kullanılan aday havuzu.
- `selected_panel_blends.csv`: pooled F1 için seçilen panel blendleri.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve label kolonları.
- `selected_summary.csv`: standart macro ve pooled metrikler.
- `pooled_f1_optimized_summary.csv`: optimize edilen threshold policy için global F1 özeti.
- `model_params.json`: aday kaynakları ve optimizasyon ayarları.

## Not
Bu seçim OOF üzerinde yapıldığı için hidden testte iyimserlik riski taşır; amacı resmi metrik pooled hesaplanıyorsa daha doğru seçim politikası bulmaktır.
