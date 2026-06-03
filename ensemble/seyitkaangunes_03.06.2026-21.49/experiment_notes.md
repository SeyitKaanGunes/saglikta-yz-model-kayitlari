# Meta-level source blend - seyitkaangunes_03.06.2026-21.49

## Amaç
Mevcut güçlü ensemble/meta adaylarını ve yeni CatBoost missingness-meta adaylarını aynı panel bazlı blend havuzunda aramak.

Selection mode: `pooled_mcc_constrained`.
Threshold policy: `best_mcc_threshold`.
Source transform: `none`.
Step: `0.05`.
F1 constraint baseline: `ensemble\seyitkaangunes_28.05.2026-18.33`.

## Kaynaklar
- `ensemble_missing_meta_18_33`: `ensemble/seyitkaangunes_28.05.2026-18.33`
- `ensemble_fp_aware_19_37`: `ensemble/seyitkaangunes_28.05.2026-19.37`
- `catboost_meta_macro_20_31`: `catboost/seyitkaangunes_03.06.2026-20.31`
- `catboost_meta_pooled_20_32`: `catboost/seyitkaangunes_03.06.2026-20.32`

## Baseline'a Göre Delta
- Macro F1 delta: `0.003108`
- Macro MCC delta: `0.016144`
- Pooled F1 delta: `0.001273`
- Pooled MCC delta: `0.007601`
- FP delta: `-12`
- FN delta: `3`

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
| 05                 | 0.7518         | 0.7731                  | 0.5236    | 0.8028   | 0.9202042636130124 | 0.7579148086528635 | 0.7882286890913448 | 685 | 300 | 533 | 2284 | 0.7809   | 0.7531            | 0.4753 | 0.8458 | 0.8839    | 0.8108 | 0.6954      |
| best_f1_threshold  | 0.8819         | 0.7730                  | 0.6350    | 0.9257   | 0.8864955221060544 | 0.969337602816362  | 0.5765829718984367 | 535 | 450 | 117 | 2700 | 0.8509   | 0.7508            | 0.5830 | 0.9050 | 0.8571    | 0.9585 | 0.5431      |
| best_mcc_threshold | 0.8819         | 0.7821                  | 0.6403    | 0.9254   | 0.8914362335685051 | 0.9637820472608064 | 0.6003924957079606 | 537 | 448 | 119 | 2698 | 0.8509   | 0.7515            | 0.5832 | 0.9049 | 0.8576    | 0.9578 | 0.5452      |

## Frontier/Shortlist Özeti
| dataset | deduped_candidate_count | shortlist_count | best_shortlist_f1 | best_shortlist_mcc |
| ------- | ----------------------- | --------------- | ----------------- | ------------------ |
| cftr    | 3                       | 3               | 0.9551            | 0.7746             |
| kanser  | 6                       | 6               | 0.9223            | 0.7288             |
| master  | 122                     | 87              | 0.8975            | 0.5646             |
| pah     | 40                      | 40              | 0.9392            | 0.5579             |

## Dosyalar
- `all_meta_source_blend_candidates.csv`: panel bazlı tüm kaynak-blend adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel blendleri.
- `selected_blend_predictions.csv`: seçilen blendlerin OOF olasılıkları ve kararları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: kaynaklar ve seçim kısıtları.
