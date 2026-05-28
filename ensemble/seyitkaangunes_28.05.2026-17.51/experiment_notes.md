# Local refined mixed MCC-constrained candidates - seyitkaangunes_28.05.2026-17.51

## Amaç
`ensemble\seyitkaangunes_28.05.2026-17.50` run'ındaki raw/rank/logit panel seçimlerinin kendi transformlarını koruyarak ağırlık çevresinde lokal arama yapmak.

Selection mode: `macro_mcc_constrained`.
Threshold policy: `best_f1_threshold`.
F1 constraint baseline: `ensemble\seyitkaangunes_28.05.2026-17.50`.
Minimum F1 constraint: `0.924387644871`.
Step/radius: `0.01` / `0.05`.

## Seçilen Panel Adayları
| dataset | source_transform | blend                                                                                 | f1_best_f1_threshold | mcc_best_f1_threshold | balanced_accuracy_best_f1_threshold | tn_best_f1_threshold | fp_best_f1_threshold | fn_best_f1_threshold | tp_best_f1_threshold |
| ------- | ---------------- | ------------------------------------------------------------------------------------- | -------------------- | --------------------- | ----------------------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | none             | catboost_seed_ensemble:0.35+xgboost:0.10+extratrees:0.43+randomforest:0.12            | 0.9468               | 0.6825                | 0.7802                              | 12                   | 9                    | 1                    | 89                   |
| kanser  | rank_sqrt        | xgboost:0.44+extratrees:0.45+randomforest:0.11                                        | 0.9201               | 0.7215                | 0.8332                              | 84                   | 36                   | 9                    | 259                  |
| master  | rank_sqrt        | catboost_single_panel:0.28+catboost_seed_ensemble:0.21+xgboost:0.08+randomforest:0.43 | 0.8946               | 0.5549                | 0.7454                              | 429                  | 353                  | 124                  | 2025                 |
| pah     | rank_square      | catboost_single_panel:0.05+randomforest:0.95                                          | 0.9362               | 0.5533                | 0.7274                              | 30                   | 32                   | 9                    | 301                  |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7459         | 0.7058                  | 0.4544    | 0.8034   | 0.8886          | 0.7970       | 0.6146            | 629 | 356 | 441 | 2376 | 0.7904   | 0.7410            | 0.4696 | 0.8564 | 0.8697    | 0.8435 | 0.6386      |
| best_f1_threshold  | 0.8802         | 0.7716                  | 0.6281    | 0.9244   | 0.8854          | 0.9671       | 0.5760            | 555 | 430 | 143 | 2674 | 0.8493   | 0.7563            | 0.5802 | 0.9032 | 0.8615    | 0.9492 | 0.5635      |
| best_mcc_threshold | 0.8802         | 0.7716                  | 0.6281    | 0.9244   | 0.8854          | 0.9671       | 0.5760            | 555 | 430 | 143 | 2674 | 0.8493   | 0.7563            | 0.5802 | 0.9032 | 0.8615    | 0.9492 | 0.5635      |

## Frontier/Shortlist Özeti
| dataset | front_size | best_front_f1 | best_front_mcc |
| ------- | ---------- | ------------- | -------------- |
| cftr    | 1          | 0.9468        | 0.6825         |
| kanser  | 1          | 0.9201        | 0.7215         |
| master  | 2          | 0.8947        | 0.5549         |
| pah     | 1          | 0.9362        | 0.5533         |

## Dosyalar
- `all_local_mixed_candidates.csv`: lokal arama adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: kaynak run, kısıt ve local grid.
