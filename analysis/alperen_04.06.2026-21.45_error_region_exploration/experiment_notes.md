# Error Region Exploration - alperen_04.06.2026-21.45_error_region_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-20.41_error_region_conditional_combo`
- Panels explored: `kanser,master`
- Method families: direct meta classifiers, probability/rank blends, uncertainty-band overlays, FP/FN risk shifts.
- Fold safety: each OOF correction is trained only on non-validation folds from the same panel.
- Primary simulated prior: `0.80` positive class.

## Decision

| panel   | recommendation               | selected_candidate                          |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:--------|:-----------------------------|:--------------------------------------------|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| kanser  | promote_score_jump_candidate | overlay_0.45_0.55_0.25__hgb_profile_label   |            0.003874 |             0.023917 |            0.033333 |         -4 |          0 |
| master  | promote_balanced_candidate   | overlay_0.42_0.58_1.00__extra_profile_label |            5.4e-05  |             0.005916 |            0.017903 |        -14 |          8 |

## Best Candidate Shortlist

| panel   | candidate                                              | method              | source                                |   f1_prior_80 |   mcc_prior_80 |       f1 |      mcc |   specificity |   recall |   fp |   fn |
|:--------|:-------------------------------------------------------|:--------------------|:--------------------------------------|--------------:|---------------:|---------:|---------:|--------------:|---------:|-----:|-----:|
| kanser  | overlay_0.45_0.55_0.25__hgb_profile_label              | uncertainty_overlay | hgb_profile_label                     |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | overlay_0.45_0.55_0.30__hgb_profile_label              | uncertainty_overlay | hgb_profile_label                     |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | overlay_0.41_0.59_0.20__hgb_profile_label              | uncertainty_overlay | hgb_profile_label                     |      0.952584 |       0.745564 | 0.927176 | 0.747651 |      0.716667 | 0.973881 |   34 |    7 |
| kanser  | overlay_0.41_0.59_0.25__hgb_profile_label              | uncertainty_overlay | hgb_profile_label                     |      0.952584 |       0.745564 | 0.927176 | 0.747651 |      0.716667 | 0.973881 |   34 |    7 |
| kanser  | overlay_0.42_0.58_0.20__hgb_profile_label              | uncertainty_overlay | hgb_profile_label                     |      0.952584 |       0.745564 | 0.927176 | 0.747651 |      0.716667 | 0.973881 |   34 |    7 |
| kanser  | overlay_0.42_0.58_0.25__hgb_profile_label              | uncertainty_overlay | hgb_profile_label                     |      0.952584 |       0.745564 | 0.927176 | 0.747651 |      0.716667 | 0.973881 |   34 |    7 |
| kanser  | overlay_0.45_0.55_0.20__hgb_profile_label              | uncertainty_overlay | hgb_profile_label                     |      0.952584 |       0.745564 | 0.927176 | 0.747651 |      0.716667 | 0.973881 |   34 |    7 |
| kanser  | overlay_0.45_0.55_0.20__logistic_label_top80           | uncertainty_overlay | logistic_label_top80                  |      0.952584 |       0.745564 | 0.927176 | 0.747651 |      0.716667 | 0.973881 |   34 |    7 |
| master  | fn_risk_up_0.20__hgb_fn_risk_top80                     | fn_risk_upshift     | hgb_fn_risk_top80                     |      0.924661 |       0.561072 | 0.899784 | 0.564778 |      0.491049 | 0.969288 |  398 |   66 |
| master  | dual_risk_0.20__hgb_fp_risk_top80__hgb_fn_risk_top80   | dual_risk_shift     | hgb_fp_risk_top80+hgb_fn_risk_top80   |      0.923748 |       0.55676  | 0.898983 | 0.561509 |      0.493606 | 0.966961 |  396 |   71 |
| master  | dual_risk_0.20__extra_fp_risk_top80__hgb_fn_risk_top80 | dual_risk_shift     | extra_fp_risk_top80+hgb_fn_risk_top80 |      0.923615 |       0.549368 | 0.897618 | 0.551352 |      0.464194 | 0.973011 |  419 |   58 |
| master  | blend_0.50__hgb_profile_label                          | probability_blend   | hgb_profile_label                     |      0.923211 |       0.549631 | 0.897695 | 0.553144 |      0.475703 | 0.969753 |  410 |   65 |
| master  | fn_risk_up_0.40__hgb_fn_risk_top80                     | fn_risk_upshift     | hgb_fn_risk_top80                     |      0.922915 |       0.543991 | 0.896655 | 0.546    |      0.457801 | 0.973011 |  424 |   58 |
| master  | overlay_0.35_0.65_0.50__logistic_label_top80           | uncertainty_overlay | logistic_label_top80                  |      0.922889 |       0.551904 | 0.898074 | 0.557256 |      0.492327 | 0.965565 |  397 |   74 |
| master  | overlay_0.36_0.64_0.50__logistic_label_top80           | uncertainty_overlay | logistic_label_top80                  |      0.922748 |       0.550841 | 0.89788  | 0.556194 |      0.491049 | 0.965565 |  398 |   74 |
| master  | overlay_0.37_0.63_0.50__logistic_label_top80           | uncertainty_overlay | logistic_label_top80                  |      0.922748 |       0.550841 | 0.89788  | 0.556194 |      0.491049 | 0.965565 |  398 |   74 |

## Combined Delta vs Reference

| scope             |   f1_reference |   f1_selected |   f1_delta |   f1_prior_80_reference |   f1_prior_80_selected |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|---------------:|--------------:|-----------:|------------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |       0.929529 |      0.931381 |   0.001852 |                0.938114 |               0.939096 |            0.000982 |             0.007458 |            0.012809 |        -18 |          8 |
| pooled_all_rows   |       0.908294 |      0.909583 |   0.001289 |                0.927047 |               0.927625 |            0.000578 |             0.007653 |            0.018274 |        -18 |          8 |
| master            |       0.899978 |      0.900821 |   0.000843 |                0.921763 |               0.921817 |            5.4e-05  |             0.005916 |            0.017903 |        -14 |          8 |
| pah               |       0.940819 |      0.940819 |   0        |                0.927103 |               0.927103 |            0        |             0        |            0        |          0 |          0 |

## Interpretation

This run is exploratory. A promoted candidate should still be treated as a registry milestone only if the delta is stable under the selected guardrails and does not create an unacceptable FN increase.
