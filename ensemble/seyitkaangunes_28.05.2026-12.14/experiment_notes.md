# Selected blend + stacking alpha search - seyitkaangunes_28.05.2026-12.14

## Amaç
Stacking modeli tek başına weighted blend'den zayıf kaldığı için sadece düşük oranlı diversity kaynağı olarak işe yarayıp yaramadığını test etmek.

Formül: `final_prob = (1 - alpha) * base_blend_prob + alpha * stacking_prob`.

Base run: `ensemble\seyitkaangunes_28.05.2026-12.00`.
Stacking run: `stacking\seyitkaangunes_28.05.2026-12.12`.
Alpha aralığı: `0.00` - `0.30`, adım `0.01`.
Seçim objective: `best_f1`.

## Panel Bazlı Seçilen Karışımlar
| dataset | blend                     | stacking_weight | best_f1_threshold | best_f1 | f1_05  | best_mcc | mcc_05 | balanced_accuracy_best_f1_threshold | balanced_accuracy_05 | fp_best_f1_threshold | fn_best_f1_threshold |
| ------- | ------------------------- | --------------- | ----------------- | ------- | ------ | -------- | ------ | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | base:1.000+stacking:0.000 | 0.0000          | 0.5653            | 0.9468  | 0.9223 | 0.6825   | 0.4880 | 0.7802                              | 0.6611               | 9                    | 1                    |
| kanser  | base:1.000+stacking:0.000 | 0.0000          | 0.4491            | 0.9192  | 0.9147 | 0.7212   | 0.7095 | 0.8401                              | 0.8410               | 33                   | 12                   |
| master  | base:1.000+stacking:0.000 | 0.0000          | 0.4218            | 0.8953  | 0.8872 | 0.5459   | 0.5309 | 0.7276                              | 0.7415               | 394                  | 88                   |
| pah     | base:1.000+stacking:0.000 | 0.0000          | 0.5390            | 0.9319  | 0.9250 | 0.5123   | 0.4350 | 0.7032                              | 0.6565               | 35                   | 9                    |

## Seçilen Karışım Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8598         | 0.7250                  | 0.5408    | 0.9123   | 0.8717          | 0.9572       | 0.4928            | 553 | 432 | 185 | 2632 | 0.8377   | 0.7479            | 0.5492 | 0.8951 | 0.8590    | 0.9343 | 0.5614      |
| best_f1_threshold  | 0.8778         | 0.7628                  | 0.6155    | 0.9233   | 0.8823          | 0.9685       | 0.5570            | 514 | 471 | 110 | 2707 | 0.8472   | 0.7414            | 0.5711 | 0.9031 | 0.8518    | 0.9610 | 0.5218      |
| best_mcc_threshold | 0.8778         | 0.7628                  | 0.6155    | 0.9233   | 0.8823          | 0.9685       | 0.5570            | 514 | 471 | 110 | 2707 | 0.8472   | 0.7414            | 0.5711 | 0.9031 | 0.8518    | 0.9610 | 0.5218      |

## Dosyalar
- `all_stacking_blend_candidates.csv`: tüm alpha adayları.
- `selected_panel_blends.csv`: panel bazlı seçilen alpha değerleri.
- `selected_blend_predictions.csv`: seçilen karışım OOF tahminleri.
- `selected_summary.csv`: macro ve pooled metrikler.
- `model_params.json`: kaynak runlar ve alpha grid.
