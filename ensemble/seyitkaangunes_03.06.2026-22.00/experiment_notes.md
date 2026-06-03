# Meta-level source blend - seyitkaangunes_03.06.2026-22.00

## Amaç
Mevcut güçlü ensemble/meta adaylarını ve yeni CatBoost missingness-meta adaylarını aynı panel bazlı blend havuzunda aramak.

Selection mode: `pooled_mcc_constrained`.
Threshold policy: `best_mcc_threshold`.
Source transform: `none`.
Step: `0.01`.
F1 constraint baseline: `ensemble\seyitkaangunes_03.06.2026-21.49`.

## Kaynaklar
- `ensemble_missing_meta_18_33`: `ensemble/seyitkaangunes_28.05.2026-18.33`
- `ensemble_fp_aware_19_37`: `ensemble/seyitkaangunes_28.05.2026-19.37`
- `catboost_meta_macro_20_31`: `catboost/seyitkaangunes_03.06.2026-20.31`
- `catboost_meta_pooled_20_32`: `catboost/seyitkaangunes_03.06.2026-20.32`

## Baseline'a Göre Delta
- Macro F1 delta: `0.000061`
- Macro MCC delta: `0.000236`
- Pooled F1 delta: `0.000184`
- Pooled MCC delta: `0.000755`
- FP delta: `0`
- FN delta: `-1`

## Seçilen Panel Blendleri
| dataset | blend                                                                                         | f1_best_mcc_threshold | mcc_best_mcc_threshold | balanced_accuracy_best_mcc_threshold | tn_best_mcc_threshold | fp_best_mcc_threshold | fn_best_mcc_threshold | tp_best_mcc_threshold |
| ------- | --------------------------------------------------------------------------------------------- | --------------------- | ---------------------- | ------------------------------------ | --------------------- | --------------------- | --------------------- | --------------------- |
| cftr    | catboost_meta_pooled_20_32:1.00                                                               | 0.9551                | 0.7746                 | 0.9008                               | 18                    | 3                     | 5                     | 85                    |
| kanser  | ensemble_fp_aware_19_37:0.97+catboost_meta_pooled_20_32:0.03                                  | 0.9223                | 0.7288                 | 0.8328                               | 83                    | 37                    | 7                     | 261                   |
| master  | ensemble_missing_meta_18_33:0.07+ensemble_fp_aware_19_37:0.04+catboost_meta_pooled_20_32:0.89 | 0.8977                | 0.5656                 | 0.7466                               | 425                   | 357                   | 108                   | 2041                  |
| pah     | ensemble_missing_meta_18_33:0.70+ensemble_fp_aware_19_37:0.28+catboost_meta_pooled_20_32:0.02 | 0.9392                | 0.5579                 | 0.6839                               | 23                    | 39                    | 1                     | 309                   |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision    | macro_recall       | macro_specificity  | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | ------------------ | ------------------ | ------------------ | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7618         | 0.7815                  | 0.5473    | 0.8100   | 0.9215566837403363 | 0.7708015248315481 | 0.7921411236303779 | 661 | 324 | 475 | 2342 | 0.7898   | 0.7512            | 0.4809 | 0.8543 | 0.8785    | 0.8314 | 0.6711      |
| best_f1_threshold  | 0.8871         | 0.7910                  | 0.6567    | 0.9286   | 0.8952012474620621 | 0.966210825503917  | 0.6158138816536431 | 549 | 436 | 121 | 2696 | 0.8535   | 0.7572            | 0.5915 | 0.9064 | 0.8608    | 0.9570 | 0.5574      |
| best_mcc_threshold | 0.8871         | 0.7910                  | 0.6567    | 0.9286   | 0.8952012474620621 | 0.966210825503917  | 0.6158138816536431 | 549 | 436 | 121 | 2696 | 0.8535   | 0.7572            | 0.5915 | 0.9064 | 0.8608    | 0.9570 | 0.5574      |

## Baseline Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision    | macro_recall       | macro_specificity  | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | ------------------ | ------------------ | ------------------ | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7612         | 0.7811                  | 0.5461    | 0.8095   | 0.9214671754796226 | 0.7699850221888751 | 0.7921411236303779 | 661 | 324 | 475 | 2342 | 0.7898   | 0.7512            | 0.4809 | 0.8543 | 0.8785    | 0.8314 | 0.6711      |
| best_f1_threshold  | 0.8870         | 0.7910                  | 0.6565    | 0.9285   | 0.895185720338395  | 0.9660944923256944 | 0.6158138816536431 | 549 | 436 | 122 | 2695 | 0.8532   | 0.7570            | 0.5908 | 0.9062 | 0.8607    | 0.9567 | 0.5574      |
| best_mcc_threshold | 0.8870         | 0.7910                  | 0.6565    | 0.9285   | 0.895185720338395  | 0.9660944923256944 | 0.6158138816536431 | 549 | 436 | 122 | 2695 | 0.8532   | 0.7570            | 0.5908 | 0.9062 | 0.8607    | 0.9567 | 0.5574      |

## Frontier/Shortlist Özeti
| dataset | deduped_candidate_count | shortlist_count | best_shortlist_f1 | best_shortlist_mcc |
| ------- | ----------------------- | --------------- | ----------------- | ------------------ |
| cftr    | 1                       | 1               | 0.9551            | 0.7746             |
| kanser  | 4                       | 4               | 0.9223            | 0.7288             |
| master  | 31                      | 31              | 0.8977            | 0.5656             |
| pah     | 13                      | 13              | 0.9392            | 0.5579             |

## Dosyalar
- `all_meta_source_blend_candidates.csv`: panel bazlı tüm kaynak-blend adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel blendleri.
- `selected_blend_predictions.csv`: seçilen blendlerin OOF olasılıkları ve kararları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: kaynaklar ve seçim kısıtları.
