# Pooled F1 panel selection - seyitkaangunes_28.05.2026-12.09

## Amaç
Şartnamedeki F1 formülü tek TP/FP/FN toplamı olarak yazıldığı için panel bazlı maksimum F1 yerine global/pooled F1'i doğrudan maksimize eden panel seçimlerini denemek.

Bu koşu yeni model eğitmez. Aday havuzu önceki ensemble OOF blend adaylarından gelir; her veri seti için bir blend seçilir.

Threshold policy: `05`.

## Seçilen Panel Blendleri
| dataset | candidate_source                                                       | blend                                                                                                 | f1_05  | mcc_05 | balanced_accuracy_05 | fp_05 | fn_05 | tp_05 |
| ------- | ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | ------ | ------ | -------------------- | ----- | ----- | ----- |
| cftr    | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv | catboost_single_panel:0.10+catboost_seed_ensemble:0.50+xgboost:0.15+extratrees:0.15+randomforest:0.10 | 0.9368 | 0.6096 | 0.7325               | 11    | 1     | 89    |
| kanser  | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv | catboost_single_panel:0.15+catboost_seed_ensemble:0.60+xgboost:0.10+extratrees:0.10+randomforest:0.05 | 0.9158 | 0.7173 | 0.8498               | 28    | 18    | 250   |
| master  | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv | catboost_single_panel:0.30+catboost_seed_ensemble:0.10+xgboost:0.05+randomforest:0.55                 | 0.8933 | 0.5457 | 0.7383               | 366   | 119   | 2030  |
| pah     | ensemble\seyitkaangunes_28.05.2026-11.29\all_fine_blend_candidates.csv | catboost_single_panel:0.25+catboost_seed_ensemble:0.20+xgboost:0.05+extratrees:0.05+randomforest:0.45 | 0.9315 | 0.4850 | 0.6629               | 41    | 4     | 306   |

## Pooled F1 Optimize Özet
| optimized_threshold_policy | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity | macro_f1 | macro_mcc | macro_balanced_accuracy |
| -------------------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- | -------- | --------- | ----------------------- |
| 05                         | 539 | 446 | 142 | 2675 | 0.8453   | 0.7484            | 0.5676 | 0.9010 | 0.8571    | 0.9496 | 0.5472      | 0.9193   | 0.5894    | 0.7459                  |

## Standart Özetler
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8717         | 0.7459                  | 0.5894    | 0.9193   | 0.8796          | 0.9634       | 0.5284            | 539 | 446 | 142 | 2675 | 0.8453   | 0.7484            | 0.5676 | 0.9010 | 0.8571    | 0.9496 | 0.5472      |
| best_f1_threshold  | 0.8708         | 0.7389                  | 0.5856    | 0.9194   | 0.8751          | 0.9693       | 0.5086            | 477 | 508 | 91  | 2726 | 0.8425   | 0.7260            | 0.5555 | 0.9010 | 0.8429    | 0.9677 | 0.4843      |
| best_mcc_threshold | 0.8719         | 0.7470                  | 0.5902    | 0.9194   | 0.8804          | 0.9624       | 0.5316            | 549 | 436 | 150 | 2667 | 0.8459   | 0.7521            | 0.5702 | 0.9010 | 0.8595    | 0.9468 | 0.5574      |

## Dosyalar
- `selected_panel_blends.csv`: pooled F1 için seçilen panel blendleri.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve label kolonları.
- `selected_summary.csv`: standart macro ve pooled metrikler.
- `pooled_f1_optimized_summary.csv`: optimize edilen threshold policy için global F1 özeti.
- `model_params.json`: aday kaynakları, aday sayısı ve optimizasyon ayarları.

## Not
Bu seçim OOF üzerinde yapıldığı için hidden testte iyimserlik riski taşır; amacı resmi metrik pooled hesaplanıyorsa daha doğru seçim politikası bulmaktır.
