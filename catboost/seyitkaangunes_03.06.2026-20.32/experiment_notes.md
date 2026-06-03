# CatBoost missingness-aware meta layer - seyitkaangunes_03.06.2026-20.32

## Amaç
CatBoost panel seed ensemble (`catboost\seyitkaangunes_28.05.2026-00.10`) olasılıklarını 18.33 mantığıyla ikinci katta missingness-aware meta modele sokmak.

Meta tahminler fold dışı üretilir: her fold için meta-model sadece diğer fold'larda eğitilir.

Selection mode: `pooled_mcc_constrained`.
Threshold policy: `best_mcc_threshold`.
F1 constraint baseline: `catboost\seyitkaangunes_28.05.2026-00.10`.

## Baseline'a Göre Delta
- Macro F1 delta: `0.035346`
- Macro MCC delta: `0.087860`
- Pooled F1 delta: `0.011352`
- Pooled MCC delta: `0.049315`
- FP delta: `-21`
- FN delta: `-44`

## Seçilen Panel Adayları
| dataset | meta_model               | feature_set              | alpha  | f1_best_mcc_threshold | mcc_best_mcc_threshold | balanced_accuracy_best_mcc_threshold | tn_best_mcc_threshold | fp_best_mcc_threshold | fn_best_mcc_threshold | tp_best_mcc_threshold |
| ------- | ------------------------ | ------------------------ | ------ | --------------------- | ---------------------- | ------------------------------------ | --------------------- | --------------------- | --------------------- | --------------------- |
| cftr    | logreg_l2_full           | probability_full_missing | 0.8000 | 0.9551                | 0.7746                 | 0.9008                               | 18                    | 3                     | 5                     | 85                    |
| kanser  | extratrees_full_balanced | probability_full_missing | 0.7000 | 0.9184                | 0.7152                 | 0.8290                               | 83                    | 37                    | 9                     | 259                   |
| master  | extratrees_full_balanced | probability_full_missing | 0.6000 | 0.8971                | 0.5624                 | 0.7447                               | 422                   | 360                   | 108                   | 2041                  |
| pah     | extratrees_full_balanced | probability_full_missing | 1.0000 | 0.9323                | 0.5059                 | 0.6903                               | 25                    | 37                    | 7                     | 303                   |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8409         | 0.7954                  | 0.5704    | 0.8937   | 0.9092          | 0.8798       | 0.7110            | 646 | 339 | 345 | 2472 | 0.8201   | 0.7667            | 0.5323 | 0.8785 | 0.8794    | 0.8775 | 0.6558      |
| best_f1_threshold  | 0.8829         | 0.7912                  | 0.6395    | 0.9257   | 0.8955          | 0.9595       | 0.6229            | 548 | 437 | 129 | 2688 | 0.8511   | 0.7553            | 0.5847 | 0.9047 | 0.8602    | 0.9542 | 0.5563      |
| best_mcc_threshold | 0.8829         | 0.7912                  | 0.6395    | 0.9257   | 0.8955          | 0.9595       | 0.6229            | 548 | 437 | 129 | 2688 | 0.8511   | 0.7553            | 0.5847 | 0.9047 | 0.8602    | 0.9542 | 0.5563      |

## CatBoost Seed Baseline Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8553         | 0.7312                  | 0.5306    | 0.9088   | 0.8738          | 0.9470       | 0.5154            | 532 | 453 | 177 | 2640 | 0.8343   | 0.7386            | 0.5369 | 0.8934 | 0.8535    | 0.9372 | 0.5401      |
| best_f1_threshold  | 0.8588         | 0.7092                  | 0.5369    | 0.9131   | 0.8594          | 0.9740       | 0.4445            | 463 | 522 | 101 | 2716 | 0.8361   | 0.7171            | 0.5352 | 0.8971 | 0.8388    | 0.9641 | 0.4701      |
| best_mcc_threshold | 0.8343         | 0.7586                  | 0.5517    | 0.8904   | 0.8932          | 0.9017       | 0.6155            | 527 | 458 | 173 | 2644 | 0.8340   | 0.7368            | 0.5354 | 0.8934 | 0.8524    | 0.9386 | 0.5350      |

## Frontier/Shortlist Özeti
| dataset | deduped_candidate_count | shortlist_count | best_shortlist_f1 | best_shortlist_mcc |
| ------- | ----------------------- | --------------- | ----------------- | ------------------ |
| cftr    | 40                      | 40              | 0.9551            | 0.7746             |
| kanser  | 46                      | 45              | 0.9187            | 0.7156             |
| master  | 83                      | 56              | 0.8971            | 0.5624             |
| pah     | 29                      | 29              | 0.9323            | 0.5151             |

## Feature Katmanları
- Probability features: CatBoost seed ensemble probability, per-seed probabilities, seed disagreement/range.
- Summary missingness: total/prefix/numeric/categorical missing counts and rates.
- Full missingness: summary missingness plus raw per-column missing indicators.
- Raw feature count: `351`.
- Missing mask feature count: `351`.

## Dosyalar
- `all_meta_candidate_scores.csv`: her dataset/meta-model/alpha adayının OOF metrikleri.
- `meta_model_oof_predictions.csv`: alpha karışımı öncesi fold dışı meta-model olasılıkları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: seçilen adayların OOF final olasılıkları ve kararları.
- `cv_predictions.csv`: CatBoost ailesiyle uyumlu seçilen final OOF olasılıkları.
- `selected_summary.csv`: macro ve pooled metrik özeti.
- `baseline_summary.csv`: CatBoost seed baseline exact-threshold özeti.
- `models/`: full OOF table üzerinde fit edilmiş final meta modeller.
- `model_params.json`: kaynak run, feature set ve model parametreleri.
