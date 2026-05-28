# Missingness-aware meta ensemble - seyitkaangunes_28.05.2026-18.34

## Amaç
`ensemble\seyitkaangunes_28.05.2026-17.51` run'ındaki güçlü blend tahminlerini bozmadan, ikinci katta missingness feature'ları ile FP/FN sınırını düzeltmek.

Meta tahminler fold dışı üretilir: her fold için meta-model sadece diğer fold'larda eğitilir.

Selection mode: `pooled_mcc_constrained`.
Threshold policy: `best_mcc_threshold`.
F1 constraint baseline: `ensemble\seyitkaangunes_28.05.2026-17.51`.

## Baseline'a Göre Delta
- Macro F1 delta: `0.000959`
- Macro MCC delta: `0.012261`
- Pooled F1 delta: `0.001688`
- Pooled MCC delta: `0.002966`
- FP delta: `18`
- FN delta: `-24`

## Seçilen Panel Adayları
| dataset | meta_model               | feature_set              | alpha  | f1_best_mcc_threshold | mcc_best_mcc_threshold | balanced_accuracy_best_mcc_threshold | tn_best_mcc_threshold | fp_best_mcc_threshold | fn_best_mcc_threshold | tp_best_mcc_threshold |
| ------- | ------------------------ | ------------------------ | ------ | --------------------- | ---------------------- | ------------------------------------ | --------------------- | --------------------- | --------------------- | --------------------- |
| cftr    | logreg_l2_full           | probability_full_missing | 0.8000 | 0.9438                | 0.7178                 | 0.8714                               | 17                    | 4                     | 6                     | 84                    |
| kanser  | extratrees_full_balanced | probability_full_missing | 0.5000 | 0.9223                | 0.7288                 | 0.8328                               | 83                    | 37                    | 7                     | 261                   |
| master  | extratrees_full_balanced | probability_full_missing | 0.3000 | 0.8963                | 0.5568                 | 0.7403                               | 414                   | 368                   | 105                   | 2044                  |
| pah     | extratrees_full_balanced | probability_full_missing | 0.0500 | 0.9392                | 0.5579                 | 0.6839                               | 23                    | 39                    | 1                     | 309                   |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7518         | 0.7731                  | 0.5236    | 0.8028   | 0.9202          | 0.7579       | 0.7882            | 685 | 300 | 533 | 2284 | 0.7809   | 0.7531            | 0.4753 | 0.8458 | 0.8839    | 0.8108 | 0.6954      |
| best_f1_threshold  | 0.8819         | 0.7730                  | 0.6350    | 0.9257   | 0.8865          | 0.9693       | 0.5766            | 535 | 450 | 117 | 2700 | 0.8509   | 0.7508            | 0.5830 | 0.9050 | 0.8571    | 0.9585 | 0.5431      |
| best_mcc_threshold | 0.8819         | 0.7821                  | 0.6403    | 0.9254   | 0.8914          | 0.9638       | 0.6004            | 537 | 448 | 119 | 2698 | 0.8509   | 0.7515            | 0.5832 | 0.9049 | 0.8576    | 0.9578 | 0.5452      |

## Baseline Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7459         | 0.7058                  | 0.4544    | 0.8034   | 0.8886          | 0.7970       | 0.6146            | 629 | 356 | 441 | 2376 | 0.7904   | 0.7410            | 0.4696 | 0.8564 | 0.8697    | 0.8435 | 0.6386      |
| best_f1_threshold  | 0.8802         | 0.7716                  | 0.6281    | 0.9244   | 0.8854          | 0.9671       | 0.5760            | 555 | 430 | 143 | 2674 | 0.8493   | 0.7563            | 0.5802 | 0.9032 | 0.8615    | 0.9492 | 0.5635      |
| best_mcc_threshold | 0.8802         | 0.7716                  | 0.6281    | 0.9244   | 0.8854          | 0.9671       | 0.5760            | 555 | 430 | 143 | 2674 | 0.8493   | 0.7563            | 0.5802 | 0.9032 | 0.8615    | 0.9492 | 0.5635      |

## Frontier/Shortlist Özeti
| dataset | deduped_candidate_count | shortlist_count | best_shortlist_f1 | best_shortlist_mcc |
| ------- | ----------------------- | --------------- | ----------------- | ------------------ |
| cftr    | 34                      | 34              | 0.9468            | 0.7178             |
| kanser  | 48                      | 45              | 0.9223            | 0.7288             |
| master  | 85                      | 57              | 0.8969            | 0.5568             |
| pah     | 42                      | 42              | 0.9392            | 0.5579             |

## Feature Katmanları
- Probability features: base source probabilities, base blend probability, probability dispersion features.
- Summary missingness: total/prefix/numeric/categorical missing counts and rates.
- Full missingness: summary missingness plus raw per-column missing indicators.
- Raw feature count: `351`.
- Missing mask feature count: `351`.

## Dosyalar
- `all_meta_candidate_scores.csv`: her dataset/meta-model/alpha adayının OOF metrikleri.
- `meta_model_oof_predictions.csv`: alpha karışımı öncesi fold dışı meta-model olasılıkları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: seçilen adayların OOF final olasılıkları ve kararları.
- `selected_summary.csv`: macro ve pooled metrik özeti.
- `model_params.json`: kaynak run, feature set ve model parametreleri.
