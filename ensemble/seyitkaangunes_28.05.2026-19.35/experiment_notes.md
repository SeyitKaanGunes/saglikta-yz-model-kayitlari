# FP-aware hybrid panels

## Amaç
`cftr` ve `kanser` panellerini 18.33 çizgisinde kilitleyip, `master` ve `pah` için FP-aware aday seçmek.

Mode: `macro_f1_fp_constrained`.
Threshold policy: `best_mcc_threshold`.
Candidate run: `ensemble\seyitkaangunes_28.05.2026-18.33`.
Lock run: `ensemble\seyitkaangunes_28.05.2026-18.33`.
Constraint run: `ensemble\seyitkaangunes_28.05.2026-17.51`.

## Constraint Run'a Göre Delta
- Macro F1 delta: `0.000304`
- Macro MCC delta: `0.011757`
- Pooled F1 delta: `-0.000229`
- Pooled MCC delta: `0.000758`
- FP delta: `-7`
- FN delta: `7`

## Seçilen Paneller
| dataset | meta_model               | feature_set              | alpha  | f1_best_mcc_threshold | mcc_best_mcc_threshold | balanced_accuracy_best_mcc_threshold | tn_best_mcc_threshold | fp_best_mcc_threshold | fn_best_mcc_threshold | tp_best_mcc_threshold |
| ------- | ------------------------ | ------------------------ | ------ | --------------------- | ---------------------- | ------------------------------------ | --------------------- | --------------------- | --------------------- | --------------------- |
| cftr    | logreg_l2_full           | probability_full_missing | 0.8000 | 0.9438                | 0.7178                 | 0.8714                               | 17                    | 4                     | 6                     | 84                    |
| kanser  | extratrees_full_balanced | probability_full_missing | 0.5000 | 0.9223                | 0.7288                 | 0.8328                               | 83                    | 37                    | 7                     | 261                   |
| master  | extratrees_full_balanced | probability_full_missing | 0.1000 | 0.8937                | 0.5548                 | 0.7490                               | 439                   | 343                   | 136                   | 2013                  |
| pah     | extratrees_full_balanced | probability_full_missing | 0.0500 | 0.9392                | 0.5579                 | 0.6839                               | 23                    | 39                    | 1                     | 309                   |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision    | macro_recall       | macro_specificity  | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | ------------------ | ------------------ | ------------------ | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7539         | 0.7713                  | 0.5248    | 0.8049   | 0.9178876209537303 | 0.7643131334550969 | 0.7783182031578408 | 654 | 331 | 478 | 2339 | 0.7872   | 0.7471            | 0.4736 | 0.8526 | 0.8760    | 0.8303 | 0.6640      |
| best_f1_threshold  | 0.8811         | 0.7719                  | 0.6327    | 0.9252   | 0.8859933018906512 | 0.9688722701034722 | 0.574984506425291  | 530 | 455 | 121 | 2696 | 0.8485   | 0.7476            | 0.5758 | 0.9035 | 0.8556    | 0.9570 | 0.5381      |
| best_mcc_threshold | 0.8814         | 0.7843                  | 0.6398    | 0.9247   | 0.8931824191657028 | 0.9601757187359111 | 0.6083848230736895 | 562 | 423 | 150 | 2667 | 0.8493   | 0.7587            | 0.5810 | 0.9030 | 0.8631    | 0.9468 | 0.5706      |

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
