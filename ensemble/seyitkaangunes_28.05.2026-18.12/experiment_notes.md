# Rank power mixed refinement - seyitkaangunes_28.05.2026-18.12

## Amaç
17.51 çizgisinde kullanılan `rank_sqrt` ve `rank_square` dönüşümlerini sabit kabul etmek yerine `rank^gamma` olarak ince ayarlamak.

Base run: `ensemble\seyitkaangunes_28.05.2026-17.51`.
Baseline F1 constraint: `ensemble\seyitkaangunes_28.05.2026-17.51`.
Selection mode: `macro_mcc_constrained`.
Minimum F1 constraint: `0.924437039317`.
Step/radius: `0.01` / `0.03`.

## Seçilen Panel Adayları
| dataset | base_source_transform | rank_power_gamma | blend                                                                                 | f1_best_f1_threshold | mcc_best_f1_threshold | balanced_accuracy_best_f1_threshold | tn_best_f1_threshold | fp_best_f1_threshold | fn_best_f1_threshold | tp_best_f1_threshold |
| ------- | --------------------- | ---------------- | ------------------------------------------------------------------------------------- | -------------------- | --------------------- | ----------------------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | none                  | none             | catboost_seed_ensemble:0.35+xgboost:0.10+extratrees:0.43+randomforest:0.12            | 0.9468               | 0.6825                | 0.7802                              | 12                   | 9                    | 1                    | 89                   |
| kanser  | rank_sqrt             | 0.35             | xgboost:0.45+extratrees:0.42+randomforest:0.13                                        | 0.9201               | 0.7215                | 0.8332                              | 84                   | 36                   | 9                    | 259                  |
| master  | rank_sqrt             | 0.5              | catboost_single_panel:0.28+catboost_seed_ensemble:0.21+xgboost:0.08+randomforest:0.43 | 0.8946               | 0.5549                | 0.7454                              | 429                  | 353                  | 124                  | 2025                 |
| pah     | rank_square           | 1.75             | catboost_single_panel:0.07+randomforest:0.93                                          | 0.9362               | 0.5533                | 0.7274                              | 30                   | 32                   | 9                    | 301                  |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7378         | 0.6790                  | 0.4198    | 0.8048   | 0.8670          | 0.8141       | 0.5439            | 596 | 389 | 421 | 2396 | 0.7870   | 0.7278            | 0.4510 | 0.8554 | 0.8603    | 0.8506 | 0.6051      |
| best_f1_threshold  | 0.8802         | 0.7716                  | 0.6281    | 0.9244   | 0.8854          | 0.9671       | 0.5760            | 555 | 430 | 143 | 2674 | 0.8493   | 0.7563            | 0.5802 | 0.9032 | 0.8615    | 0.9492 | 0.5635      |
| best_mcc_threshold | 0.8802         | 0.7716                  | 0.6281    | 0.9244   | 0.8854          | 0.9671       | 0.5760            | 555 | 430 | 143 | 2674 | 0.8493   | 0.7563            | 0.5802 | 0.9032 | 0.8615    | 0.9492 | 0.5635      |

## Frontier/Shortlist Özeti
| dataset | front_size | best_front_f1 | best_front_mcc |
| ------- | ---------- | ------------- | -------------- |
| cftr    | 1          | 0.9468        | 0.6825         |
| kanser  | 1          | 0.9201        | 0.7215         |
| master  | 4          | 0.8949        | 0.5549         |
| pah     | 1          | 0.9362        | 0.5533         |

## Dosyalar
- `all_rank_power_candidates.csv`: gamma ve ağırlık lokal arama adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: seçilen adayların OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: gamma grid ve kısıtlar.
