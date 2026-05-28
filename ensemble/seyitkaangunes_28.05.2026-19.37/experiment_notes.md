# FP-aware hybrid panels

## Amaç
`cftr` ve `kanser` panellerini 18.33 çizgisinde kilitleyip, `master` ve `pah` için FP-aware aday seçmek.

Mode: `pooled_f1_fp_constrained`.
Threshold policy: `best_mcc_threshold`.
Candidate run: `ensemble\seyitkaangunes_28.05.2026-18.33`.
Lock run: `ensemble\seyitkaangunes_28.05.2026-18.33`.
Constraint run: `ensemble\seyitkaangunes_28.05.2026-17.51`.

## Constraint Run'a Göre Delta
- Macro F1 delta: `-0.000150`
- Macro MCC delta: `0.010928`
- Pooled F1 delta: `0.000207`
- Pooled MCC delta: `0.001968`
- FP delta: `-5`
- FN delta: `3`

## Seçilen Paneller
| dataset | meta_model               | feature_set              | alpha  | f1_best_mcc_threshold | mcc_best_mcc_threshold | balanced_accuracy_best_mcc_threshold | tn_best_mcc_threshold | fp_best_mcc_threshold | fn_best_mcc_threshold | tp_best_mcc_threshold |
| ------- | ------------------------ | ------------------------ | ------ | --------------------- | ---------------------- | ------------------------------------ | --------------------- | --------------------- | --------------------- | --------------------- |
| cftr    | logreg_l2_full           | probability_full_missing | 0.8000 | 0.9438                | 0.7178                 | 0.8714                               | 17                    | 4                     | 6                     | 84                    |
| kanser  | extratrees_full_balanced | probability_full_missing | 0.5000 | 0.9223                | 0.7288                 | 0.8328                               | 83                    | 37                    | 7                     | 261                   |
| master  | histgb_full              | probability_full_missing | 0.6000 | 0.8948                | 0.5560                 | 0.7461                               | 430                   | 352                   | 124                   | 2025                  |
| pah     | baseline                 | base_blend               | 0.0000 | 0.9362                | 0.5533                 | 0.7274                               | 30                    | 32                    | 9                     | 301                   |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision    | macro_recall       | macro_specificity  | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | ------------------ | ------------------ | ------------------ | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7583         | 0.7689                  | 0.5337    | 0.8084   | 0.9154176055663004 | 0.7775829964071077 | 0.7602916376929454 | 586 | 399 | 358 | 2459 | 0.8009   | 0.7339            | 0.4744 | 0.8666 | 0.8604    | 0.8729 | 0.5949      |
| best_f1_threshold  | 0.8810         | 0.7833                  | 0.6330    | 0.9248   | 0.8901539083074975 | 0.9630023230913585 | 0.6035300059715331 | 538 | 447 | 124 | 2693 | 0.8498   | 0.7511            | 0.5802 | 0.9041 | 0.8576    | 0.9560 | 0.5462      |
| best_mcc_threshold | 0.8810         | 0.7944                  | 0.6390    | 0.9243   | 0.8965506155396405 | 0.9551201039713544 | 0.63373339167364   | 560 | 425 | 146 | 2671 | 0.8498   | 0.7583            | 0.5822 | 0.9034 | 0.8627    | 0.9482 | 0.5685      |

## Constraint Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision    | macro_recall       | macro_specificity  | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | ------------------ | ------------------ | ------------------ | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7459         | 0.7058                  | 0.4544    | 0.8034   | 0.8886325633767601 | 0.7969600524947477 | 0.6146143450367523 | 629 | 356 | 441 | 2376 | 0.7904   | 0.7410            | 0.4696 | 0.8564 | 0.8697    | 0.8435 | 0.6386      |
| best_f1_threshold  | 0.8802         | 0.7716                  | 0.6281    | 0.9244   | 0.8853973000643347 | 0.967143321218452  | 0.5759732223885345 | 555 | 430 | 143 | 2674 | 0.8493   | 0.7563            | 0.5802 | 0.9032 | 0.8615    | 0.9492 | 0.5635      |
| best_mcc_threshold | 0.8802         | 0.7716                  | 0.6281    | 0.9244   | 0.8853973000643347 | 0.967143321218452  | 0.5759732223885345 | 555 | 430 | 143 | 2674 | 0.8493   | 0.7563            | 0.5802 | 0.9032 | 0.8615    | 0.9492 | 0.5635      |

## Aday Havuzu Özeti
| dataset | candidate_count | best_f1 | best_mcc | min_fp | selected_from |
| ------- | --------------- | ------- | -------- | ------ | ------------- |
| master  | 85              | 0.8969  | 0.5568   | 309    | variable      |
| pah     | 42              | 0.9392  | 0.5579   | 24     | variable      |
| cftr    | 1               | 0.9438  | 0.7178   | 4      | locked        |
| kanser  | 1               | 0.9223  | 0.7288   | 37     | locked        |

## Dosyalar
- `selected_panel_blends.csv`: kilitli ve değişken panellerden seçilen final satırlar.
- `selected_blend_predictions.csv`: seçilen panellerin OOF olasılıkları ve kararları.
- `selected_summary.csv`: macro/pooled metrikler.
- `candidate_pool_summary.csv`: değişken paneller için aday havuzu özeti.
- `model_params.json`: seçim modu ve kısıtlar.
