# Meta-level source blend - seyitkaangunes_03.06.2026-21.51

## Amaç
Mevcut güçlü ensemble/meta adaylarını ve yeni CatBoost missingness-meta adaylarını aynı panel bazlı blend havuzunda aramak.

Selection mode: `macro_mcc_constrained`.
Threshold policy: `best_mcc_threshold`.
Source transform: `none`.
Step: `0.05`.
F1 constraint baseline: `catboost\seyitkaangunes_03.06.2026-20.32`.

## Kaynaklar
- `ensemble_missing_meta_18_33`: `ensemble/seyitkaangunes_28.05.2026-18.33`
- `ensemble_fp_aware_19_37`: `ensemble/seyitkaangunes_28.05.2026-19.37`
- `catboost_meta_macro_20_31`: `catboost/seyitkaangunes_03.06.2026-20.31`
- `catboost_meta_pooled_20_32`: `catboost/seyitkaangunes_03.06.2026-20.32`

## Baseline'a Göre Delta
- Macro F1 delta: `0.002768`
- Macro MCC delta: `0.016950`
- Pooled F1 delta: `0.001441`
- Pooled MCC delta: `0.006068`
- FP delta: `-1`
- FN delta: `-7`

## Seçilen Panel Blendleri
| dataset | blend                                                                                         | f1_best_mcc_threshold | mcc_best_mcc_threshold | balanced_accuracy_best_mcc_threshold | tn_best_mcc_threshold | fp_best_mcc_threshold | fn_best_mcc_threshold | tp_best_mcc_threshold |
| ------- | --------------------------------------------------------------------------------------------- | --------------------- | ---------------------- | ------------------------------------ | --------------------- | --------------------- | --------------------- | --------------------- |
| cftr    | catboost_meta_pooled_20_32:1.00                                                               | 0.9551                | 0.7746                 | 0.9008                               | 18                    | 3                     | 5                     | 85                    |
| kanser  | ensemble_fp_aware_19_37:1.00                                                                  | 0.9223                | 0.7288                 | 0.8328                               | 83                    | 37                    | 7                     | 261                   |
| master  | ensemble_missing_meta_18_33:0.05+ensemble_fp_aware_19_37:0.05+catboost_meta_pooled_20_32:0.90 | 0.8975                | 0.5646                 | 0.7464                               | 425                   | 357                   | 109                   | 2040                  |
| pah     | ensemble_missing_meta_18_33:0.80+ensemble_fp_aware_19_37:0.20                                 | 0.9392                | 0.5579                 | 0.6839                               | 23                    | 39                    | 1                     | 309                   |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision    | macro_recall       | macro_specificity  | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | ------------------ | ------------------ | ------------------ | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7612         | 0.7811                  | 0.5461    | 0.8095   | 0.9214671754796226 | 0.7699850221888751 | 0.7921411236303779 | 661 | 324 | 475 | 2342 | 0.7898   | 0.7512            | 0.4809 | 0.8543 | 0.8785    | 0.8314 | 0.6711      |
| best_f1_threshold  | 0.8870         | 0.7910                  | 0.6565    | 0.9285   | 0.895185720338395  | 0.9660944923256944 | 0.6158138816536431 | 549 | 436 | 122 | 2695 | 0.8532   | 0.7570            | 0.5908 | 0.9062 | 0.8607    | 0.9567 | 0.5574      |
| best_mcc_threshold | 0.8870         | 0.7910                  | 0.6565    | 0.9285   | 0.895185720338395  | 0.9660944923256944 | 0.6158138816536431 | 549 | 436 | 122 | 2695 | 0.8532   | 0.7570            | 0.5908 | 0.9062 | 0.8607    | 0.9567 | 0.5574      |

## Baseline Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision    | macro_recall       | macro_specificity  | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | ------------------ | ------------------ | ------------------ | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8409         | 0.7954                  | 0.5704    | 0.8937   | 0.9092016462339286 | 0.8798391425117715 | 0.7109602185895396 | 646 | 339 | 345 | 2472 | 0.8201   | 0.7667            | 0.5323 | 0.8785 | 0.8794    | 0.8775 | 0.6558      |
| best_f1_threshold  | 0.8829         | 0.7912                  | 0.6395    | 0.9257   | 0.8955370088666263 | 0.9595064441847064 | 0.622919318498788  | 548 | 437 | 129 | 2688 | 0.8511   | 0.7553            | 0.5847 | 0.9047 | 0.8602    | 0.9542 | 0.5563      |
| best_mcc_threshold | 0.8829         | 0.7912                  | 0.6395    | 0.9257   | 0.8955370088666263 | 0.9595064441847064 | 0.622919318498788  | 548 | 437 | 129 | 2688 | 0.8511   | 0.7553            | 0.5847 | 0.9047 | 0.8602    | 0.9542 | 0.5563      |

## Frontier/Shortlist Özeti
| dataset | front_size | best_front_f1 | best_front_mcc |
| ------- | ---------- | ------------- | -------------- |
| cftr    | 1          | 0.9551        | 0.7746         |
| kanser  | 1          | 0.9223        | 0.7288         |
| master  | 1          | 0.8975        | 0.5646         |
| pah     | 1          | 0.9392        | 0.5579         |

## Dosyalar
- `all_meta_source_blend_candidates.csv`: panel bazlı tüm kaynak-blend adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel blendleri.
- `selected_blend_predictions.csv`: seçilen blendlerin OOF olasılıkları ve kararları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: kaynaklar ve seçim kısıtları.
