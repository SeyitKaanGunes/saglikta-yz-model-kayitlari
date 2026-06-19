# PDR continuous weight optimization - seyitkaangunes_18.06.2026-21.09_deep_transforms_mcc_pdr_weightopt

## Aim
Optimize panel-specific blend weights over the existing aligned OOF probability sources using differential evolution.

This is an OOF-level optimization step; it does not train new base models.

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
- `alternative_00_02_fn2__rank`
- `alternative_00_02_fn2__temp0_5`
- `alternative_00_02_fn2__temp2_0`
- `alternative_23_36_specificity_heavy__rank`
- `alternative_23_36_specificity_heavy__temp0_5`
- `alternative_23_36_specificity_heavy__temp2_0`
- `catboost_panel_native_missing_baseline__rank`
- `catboost_panel_native_missing_baseline__temp0_5`
- `catboost_panel_native_missing_baseline__temp2_0`
- `catboost_strong_single_reference__rank`
- `catboost_strong_single_reference__temp0_5`
- `catboost_strong_single_reference__temp2_0`
- `selected_00_58_fn0__rank`
- `selected_00_58_fn0__temp0_5`
- `selected_00_58_fn0__temp2_0`
- `xgboost_28_05__rank`
- `xgboost_28_05__temp0_5`
- `xgboost_28_05__temp2_0`
- `extratrees_28_05__rank`
- `extratrees_28_05__temp0_5`
- `extratrees_28_05__temp2_0`
- `randomforest_28_05__rank`
- `randomforest_28_05__temp0_5`
- `randomforest_28_05__temp2_0`
- `lightgbm_pdr__rank`
- `lightgbm_pdr__temp0_5`
- `lightgbm_pdr__temp2_0`

## Summary
```
                  model_id             scope  rows  tn  fp  fn   tp  accuracy  balanced_accuracy  precision   recall  specificity       f1      mcc  precision_prior_80  f1_prior_80  mcc_prior_80  specificity_prior_80  recall_prior_80   pr_auc  roc_auc    objective
pdr_weightopt_mcc_prior_80 macro_equal_panel  3802 604 381 134 2683  0.900802           0.821092   0.910504 0.965163     0.677021 0.936631 0.699982            0.924113      0.94373      0.695429              0.677021         0.965163 0.950651 0.876241 mcc_prior_80
```
