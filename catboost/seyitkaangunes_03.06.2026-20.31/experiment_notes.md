# CatBoost missingness-aware meta layer - seyitkaangunes_03.06.2026-20.31

## Amaç
CatBoost panel seed ensemble (`catboost\seyitkaangunes_28.05.2026-00.10`) olasılıklarını 18.33 mantığıyla ikinci katta missingness-aware meta modele sokmak.

Meta tahminler fold dışı üretilir: her fold için meta-model sadece diğer fold'larda eğitilir.

Selection mode: `macro_mcc_constrained`.
Threshold policy: `best_mcc_threshold`.
F1 constraint baseline: `catboost\seyitkaangunes_28.05.2026-00.10`.

## Baseline'a Göre Delta
- Macro F1 delta: `0.034735`
- Macro MCC delta: `0.090266`
- Pooled F1 delta: `0.011039`
- Pooled MCC delta: `0.048910`
- FP delta: `-25`
- FN delta: `-39`

## Seçilen Panel Adayları
| dataset | meta_model               | feature_set              | alpha  | f1_best_mcc_threshold | mcc_best_mcc_threshold | balanced_accuracy_best_mcc_threshold | tn_best_mcc_threshold | fp_best_mcc_threshold | fn_best_mcc_threshold | tp_best_mcc_threshold |
| ------- | ------------------------ | ------------------------ | ------ | --------------------- | ---------------------- | ------------------------------------ | --------------------- | --------------------- | --------------------- | --------------------- |
| cftr    | logreg_l2_full           | probability_full_missing | 0.8000 | 0.9551                | 0.7746                 | 0.9008                               | 18                    | 3                     | 5                     | 85                    |
| kanser  | extratrees_full_balanced | probability_full_missing | 0.8000 | 0.9187                | 0.7156                 | 0.8267                               | 82                    | 38                    | 8                     | 260                   |
| master  | extratrees_full_balanced | probability_full_missing | 0.6000 | 0.8971                | 0.5624                 | 0.7447                               | 422                   | 360                   | 108                   | 2041                  |
| pah     | extratrees_full_balanced | probability_full_missing | 0.9000 | 0.9296                | 0.5151                 | 0.7210                               | 30                    | 32                    | 13                    | 297                   |

## Seçilen Kombinasyon Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8503         | 0.7994                  | 0.5830    | 0.9005   | 0.9096          | 0.8918       | 0.7069            | 645 | 340 | 330 | 2487 | 0.8238   | 0.7688            | 0.5395 | 0.8813 | 0.8797    | 0.8829 | 0.6548      |
| best_f1_threshold  | 0.8822         | 0.7789                  | 0.6346    | 0.9258   | 0.8910          | 0.9653       | 0.5926            | 540 | 445 | 122 | 2695 | 0.8509   | 0.7525            | 0.5834 | 0.9048 | 0.8583    | 0.9567 | 0.5482      |
| best_mcc_threshold | 0.8822         | 0.7983                  | 0.6419    | 0.9251   | 0.8978          | 0.9556       | 0.6410            | 552 | 433 | 134 | 2683 | 0.8509   | 0.7564            | 0.5843 | 0.9044 | 0.8610    | 0.9524 | 0.5604      |

## CatBoost Seed Baseline Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.8553         | 0.7312                  | 0.5306    | 0.9088   | 0.8738          | 0.9470       | 0.5154            | 532 | 453 | 177 | 2640 | 0.8343   | 0.7386            | 0.5369 | 0.8934 | 0.8535    | 0.9372 | 0.5401      |
| best_f1_threshold  | 0.8588         | 0.7092                  | 0.5369    | 0.9131   | 0.8594          | 0.9740       | 0.4445            | 463 | 522 | 101 | 2716 | 0.8361   | 0.7171            | 0.5352 | 0.8971 | 0.8388    | 0.9641 | 0.4701      |
| best_mcc_threshold | 0.8343         | 0.7586                  | 0.5517    | 0.8904   | 0.8932          | 0.9017       | 0.6155            | 527 | 458 | 173 | 2644 | 0.8340   | 0.7368            | 0.5354 | 0.8934 | 0.8524    | 0.9386 | 0.5350      |

## Frontier/Shortlist Özeti
| dataset | front_size | best_front_f1 | best_front_mcc |
| ------- | ---------- | ------------- | -------------- |
| cftr    | 1          | 0.9551        | 0.7746         |
| kanser  | 1          | 0.9187        | 0.7156         |
| master  | 1          | 0.8971        | 0.5624         |
| pah     | 2          | 0.9323        | 0.5151         |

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
