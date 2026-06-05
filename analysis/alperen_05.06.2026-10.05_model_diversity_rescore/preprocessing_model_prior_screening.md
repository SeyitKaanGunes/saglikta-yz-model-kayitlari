# Prior-aware CV run screening - alperen_05.06.2026-10.05_model_diversity_rescore

## Amaç

Bu analiz mevcut CatBoost, XGBoost, ExtraTrees ve RandomForest OOF/CV tahminlerini aynı karar kuralıyla yeniden skorlar. Yeni model eğitimi yapılmaz; amaç preprocessing ve model aileleri arasında F1-first, MCC/specificity-guarded seçim için kanıt üretmektir.

## En Yüksek Macro F1@80 Adayları

| model_family | run_folder | variant | panel_config_summary | f1 | mcc | balanced_accuracy | specificity | f1_prior_80 | mcc_prior_80 | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost | catboost\seyitkaangunes_03.06.2026-20.32 | catboost_seed_missingness_aware_meta_layer |  | 0.925737 | 0.639516 | 0.791213 | 0.622919 | 0.934726 | 0.637423 | 437 | 129 |
| catboost | catboost\seyitkaangunes_03.06.2026-20.31 | catboost_seed_missingness_aware_meta_layer |  | 0.925763 | 0.634646 | 0.778944 | 0.592610 | 0.934387 | 0.630888 | 445 | 122 |
| catboost | catboost\alperen_03.06.2026-01.00 | panel_specific_seed_ensemble | cftr:drop_high_missing_row_missing_stats_native@drop0.9; kanser:drop_high_missing_native@drop0.9; master:rare_cat_drop_high_missing_row_missing_stats_native@drop0.9; pah:drop_high_missing_row_missing_stats_native@drop0.9 | 0.920373 | 0.599908 | 0.763941 | 0.570385 | 0.927543 | 0.593625 | 417 | 151 |
| catboost | catboost\seyitkaangunes_18.05.2026-13.34 |  |  | 0.918209 | 0.589497 | 0.767055 | 0.580258 | 0.926912 | 0.588610 | 446 | 131 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.40 | drop_high_missing_row_missing_stats_native |  | 0.916748 | 0.580829 | 0.746764 | 0.529351 | 0.926264 | 0.580531 | 436 | 141 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.53 | row_missing_stats_clip_median_indicators |  | 0.917187 | 0.571194 | 0.743765 | 0.524788 | 0.925228 | 0.567713 | 472 | 107 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.47 | rare_cat_drop_high_missing_row_missing_stats_native |  | 0.917181 | 0.584405 | 0.762366 | 0.572519 | 0.925013 | 0.581181 | 417 | 159 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.04 | row_missing_stats_native |  | 0.917109 | 0.575177 | 0.747926 | 0.536004 | 0.924905 | 0.571337 | 430 | 151 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.22 | rare_cat_row_missing_stats_native |  | 0.915667 | 0.564084 | 0.745866 | 0.533609 | 0.923834 | 0.561638 | 458 | 126 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.12 | row_missing_stats_median_indicators |  | 0.916383 | 0.579326 | 0.759339 | 0.568680 | 0.923462 | 0.573723 | 443 | 134 |
| catboost | catboost\seyitkaangunes_18.05.2026-13.58 | mean_impute_indicators |  | 0.913741 | 0.540977 | 0.719125 | 0.468667 | 0.922557 | 0.538766 | 490 | 104 |
| catboost | catboost\seyitkaangunes_27.05.2026-23.53 | drop_high_missing_mean_impute |  | 0.913705 | 0.556286 | 0.727320 | 0.490215 | 0.922183 | 0.549117 | 487 | 151 |

## En Güçlü MCC/Specificity Guardrail Adayları

| model_family | run_folder | variant | panel_config_summary | f1 | mcc | balanced_accuracy | specificity | f1_prior_80 | mcc_prior_80 | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost | catboost\seyitkaangunes_03.06.2026-20.32 | catboost_seed_missingness_aware_meta_layer |  | 0.925737 | 0.639516 | 0.791213 | 0.622919 | 0.934726 | 0.637423 | 437 | 129 |
| catboost | catboost\seyitkaangunes_03.06.2026-20.31 | catboost_seed_missingness_aware_meta_layer |  | 0.925763 | 0.634646 | 0.778944 | 0.592610 | 0.934387 | 0.630888 | 445 | 122 |
| catboost | catboost\alperen_03.06.2026-01.00 | panel_specific_seed_ensemble | cftr:drop_high_missing_row_missing_stats_native@drop0.9; kanser:drop_high_missing_native@drop0.9; master:rare_cat_drop_high_missing_row_missing_stats_native@drop0.9; pah:drop_high_missing_row_missing_stats_native@drop0.9 | 0.920373 | 0.599908 | 0.763941 | 0.570385 | 0.927543 | 0.593625 | 417 | 151 |
| catboost | catboost\seyitkaangunes_18.05.2026-13.34 |  |  | 0.918209 | 0.589497 | 0.767055 | 0.580258 | 0.926912 | 0.588610 | 446 | 131 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.47 | rare_cat_drop_high_missing_row_missing_stats_native |  | 0.917181 | 0.584405 | 0.762366 | 0.572519 | 0.925013 | 0.581181 | 417 | 159 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.40 | drop_high_missing_row_missing_stats_native |  | 0.916748 | 0.580829 | 0.746764 | 0.529351 | 0.926264 | 0.580531 | 436 | 141 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.12 | row_missing_stats_median_indicators |  | 0.916383 | 0.579326 | 0.759339 | 0.568680 | 0.923462 | 0.573723 | 443 | 134 |
| catboost | catboost\seyitkaangunes_27.05.2026-23.40 | drop_high_missing_mean_impute |  | 0.913744 | 0.578873 | 0.758854 | 0.571586 | 0.921818 | 0.571268 | 483 | 143 |
| catboost | catboost\seyitkaangunes_27.05.2026-23.14 | drop_high_missing_mean_impute |  | 0.913357 | 0.578319 | 0.759172 | 0.573504 | 0.921349 | 0.570212 | 477 | 147 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.04 | row_missing_stats_native |  | 0.917109 | 0.575177 | 0.747926 | 0.536004 | 0.924905 | 0.571337 | 430 | 151 |
| catboost | catboost\seyitkaangunes_18.05.2026-14.53 | row_missing_stats_clip_median_indicators |  | 0.917187 | 0.571194 | 0.743765 | 0.524788 | 0.925228 | 0.567713 | 472 | 107 |
| catboost | catboost\seyitkaangunes_27.05.2026-23.23 | drop_high_missing_clip_mean_impute |  | 0.912381 | 0.564937 | 0.752705 | 0.557396 | 0.921286 | 0.560478 | 539 | 103 |

## Teknik Karar

Mevcut en iyi genel çizgi hâlâ ensemble tarafındadır. Tekil preprocessing/model adayları, özellikle missingness ve high-missing drop varyantları, belirli panellerde destekleyici sinyal üretir; ancak ensemble operating point'i doğrudan geçmeyen tekil adaylar final varsayılan yapılmaz. Bu çıktılar yeni blend havuzuna aday seçmek ve PDR'da preprocessing kararını gerekçelendirmek için kullanılmalıdır.
