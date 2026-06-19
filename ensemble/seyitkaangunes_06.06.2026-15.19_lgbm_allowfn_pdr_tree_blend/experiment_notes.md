# PDR + tree blend search - seyitkaangunes_06.06.2026-15.19_lgbm_allowfn_pdr_tree_blend

## Aim
Blend the PDR OOF candidate probabilities with additional tree-model OOF sources and select panel-specific operating points.

## Search setup
- Objective: `f1_prior_80`
- Positive prior used for prior-adjusted metrics: `0.80`
- FN cap against selected PDR baseline: `False`
- Max sources per blend: `3`
- Pair step: `0.05`
- Triple step: `0.1`
- Threshold grid size: `401`

## Sources
- `alternative_00_02_fn2`
- `alternative_23_36_specificity_heavy`
- `catboost_panel_native_missing_baseline`
- `catboost_strong_single_reference`
- `selected_00_58_fn0`
- `xgboost_28_05`
- `extratrees_28_05`
- `randomforest_28_05`
- `lightgbm_pdr`

## Tree run files
- `xgboost_28_05`: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\xgboost\seyitkaangunes_28.05.2026-00.35\cv_predictions.csv`
- `extratrees_28_05`: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\extratrees\seyitkaangunes_28.05.2026-00.40\cv_predictions.csv`
- `randomforest_28_05`: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\randomforest\seyitkaangunes_28.05.2026-00.45\cv_predictions.csv`
- `lightgbm_pdr`: `C:\Users\Seyit Kaan\Desktop\saglıkta_yz\lightgbm\seyitkaangunes_06.06.2026-15.17_pdrtree\cv_predictions.csv`

## Macro result
- Baseline selected PDR F1@80: `0.940288`
- Tree-blend selected F1@80: `0.942148`
- Delta F1@80: `+0.001860`
- Baseline selected PDR MCC@80: `0.674792`
- Tree-blend selected MCC@80: `0.676361`
- Delta MCC@80: `+0.001569`

## Baseline panels
| panel  | candidate          | threshold         | f1_prior_80 | mcc_prior_80 | f1     | mcc    | specificity | fp  | fn  |
| ------ | ------------------ | ----------------- | ----------- | ------------ | ------ | ------ | ----------- | --- | --- |
| CFTR   | selected_00_58_fn0 | 0.521368671737    | 0.9539      | 0.7793       | 0.9551 | 0.7746 | 0.8571      | 3   | 5   |
| KANSER | selected_00_58_fn0 | 0.391046665461    | 0.9575      | 0.7751       | 0.9355 | 0.7789 | 0.7583      | 29  | 7   |
| MASTER | selected_00_58_fn0 | 0.333483603014    | 0.9227      | 0.5786       | 0.9020 | 0.5919 | 0.5882      | 322 | 119 |
| PAH    | selected_00_58_fn0 | 0;0.0223013612188 | 0.9271      | 0.5662       | 0.9408 | 0.5740 | 0.3710      | 39  | 0   |

## Selected tree-blend panels
| panel  | candidate                                                                                | threshold | f1_prior_80 | mcc_prior_80 | f1     | mcc    | specificity | fp  | fn |
| ------ | ---------------------------------------------------------------------------------------- | --------- | ----------- | ------------ | ------ | ------ | ----------- | --- | -- |
| CFTR   | alternative_00_02_fn2:0.60+catboost_panel_native_missing_baseline:0.10+lightgbm_pdr:0.30 | 0.5610    | 0.9540      | 0.7688       | 0.9556 | 0.7651 | 0.8095      | 4   | 4  |
| KANSER | alternative_00_02_fn2                                                                    | 0.3911    | 0.9575      | 0.7777       | 0.9369 | 0.7849 | 0.7750      | 27  | 8  |
| MASTER | alternative_00_02_fn2:0.75+randomforest_28_05:0.25                                       | 0.2783    | 0.9241      | 0.5498       | 0.8976 | 0.5499 | 0.4514      | 429 | 50 |
| PAH    | alternative_00_02_fn2:0.70+extratrees_28_05:0.30                                         | 0.2602    | 0.9329      | 0.6092       | 0.9444 | 0.6091 | 0.4839      | 32  | 4  |

## Output files
- `pdr_tree_candidate_scores.csv`
- `pdr_tree_selected_panel_blends.csv`
- `pdr_tree_selected_predictions.csv`
- `pdr_tree_model_comparison_summary.csv`
- `pdr_tree_baseline_panel_metrics.csv`
