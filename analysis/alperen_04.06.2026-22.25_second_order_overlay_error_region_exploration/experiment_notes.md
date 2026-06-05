# Error Region Exploration - alperen_04.06.2026-22.25_second_order_overlay_error_region_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-21.45_fine_overlay_mcc`
- Panels explored: `kanser,master`
- Method families: direct meta classifiers, probability/rank blends, uncertainty-band overlays, FP/FN risk shifts.
- Fold safety: each OOF correction is trained only on non-validation folds from the same panel.
- Primary simulated prior: `0.80` positive class.

## Decision

| panel   | recommendation               | selected_candidate                      |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:--------|:-----------------------------|:----------------------------------------|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| kanser  | promote_score_jump_candidate | overlay_0.43_0.57_0.90__hgb_error_top80 |            0.002927 |              0.01772 |               0.025 |         -3 |          0 |
| master  | keep_reference               | reference_current                       |            0        |              0       |               0     |          0 |          0 |

## Best Candidate Shortlist

| panel   | candidate                                              | method              | source                                |   f1_prior_80 |   mcc_prior_80 |       f1 |      mcc |   specificity |   recall |   fp |   fn |
|:--------|:-------------------------------------------------------|:--------------------|:--------------------------------------|--------------:|---------------:|---------:|---------:|--------------:|---------:|-----:|-----:|
| kanser  | overlay_0.43_0.57_0.90__hgb_error_top80                | uncertainty_overlay | hgb_error_top80                       |      0.956482 |       0.769231 | 0.93381  | 0.772667 |      0.75     | 0.973881 |   30 |    7 |
| kanser  | overlay_0.43_0.57_1.00__hgb_error_top80                | uncertainty_overlay | hgb_error_top80                       |      0.956482 |       0.769231 | 0.93381  | 0.772667 |      0.75     | 0.973881 |   30 |    7 |
| kanser  | overlay_0.42_0.58_0.90__hgb_error_top80                | uncertainty_overlay | hgb_error_top80                       |      0.955546 |       0.765948 | 0.933573 | 0.772344 |      0.758333 | 0.970149 |   29 |    8 |
| kanser  | overlay_0.42_0.58_1.00__hgb_error_top80                | uncertainty_overlay | hgb_error_top80                       |      0.955546 |       0.765948 | 0.933573 | 0.772344 |      0.758333 | 0.970149 |   29 |    8 |
| kanser  | overlay_0.40_0.60_0.35__hgb_error_top80                | uncertainty_overlay | hgb_error_top80                       |      0.955504 |       0.763344 | 0.932143 | 0.766424 |      0.741667 | 0.973881 |   31 |    7 |
| kanser  | overlay_0.40_0.60_0.40__hgb_error_top80                | uncertainty_overlay | hgb_error_top80                       |      0.955504 |       0.763344 | 0.932143 | 0.766424 |      0.741667 | 0.973881 |   31 |    7 |
| kanser  | overlay_0.41_0.59_0.35__hgb_error_top80                | uncertainty_overlay | hgb_error_top80                       |      0.955504 |       0.763344 | 0.932143 | 0.766424 |      0.741667 | 0.973881 |   31 |    7 |
| kanser  | overlay_0.41_0.59_0.40__hgb_error_top80                | uncertainty_overlay | hgb_error_top80                       |      0.955504 |       0.763344 | 0.932143 | 0.766424 |      0.741667 | 0.973881 |   31 |    7 |
| master  | rank_blend_0.15__logistic_label_top80                  | rank_blend          | logistic_label_top80                  |      0.923298 |       0.576846 | 0.902013 | 0.588769 |      0.574169 | 0.948813 |  333 |  110 |
| master  | blend_0.20__logistic_label_top80                       | probability_blend   | logistic_label_top80                  |      0.923097 |       0.576751 | 0.901926 | 0.588996 |      0.576726 | 0.947883 |  331 |  112 |
| master  | rank_blend_0.20__logistic_label_top80                  | rank_blend          | logistic_label_top80                  |      0.923097 |       0.576751 | 0.901926 | 0.588996 |      0.576726 | 0.947883 |  331 |  112 |
| master  | fn_risk_up_0.20__hgb_fn_risk_top80                     | fn_risk_upshift     | hgb_fn_risk_top80                     |      0.923004 |       0.556106 | 0.898784 | 0.562626 |      0.506394 | 0.962773 |  386 |   80 |
| master  | blend_0.15__logistic_label_top80                       | probability_blend   | logistic_label_top80                  |      0.92291  |       0.574747 | 0.90157  | 0.586806 |      0.57289  | 0.948348 |  334 |  111 |
| master  | rank_blend_0.10__logistic_label_top80                  | rank_blend          | logistic_label_top80                  |      0.922867 |       0.573769 | 0.901415 | 0.585655 |      0.570332 | 0.948813 |  336 |  110 |
| master  | dual_risk_0.20__extra_fp_risk_top80__hgb_fn_risk_top80 | dual_risk_shift     | extra_fp_risk_top80+hgb_fn_risk_top80 |      0.922859 |       0.544502 | 0.896759 | 0.546953 |      0.461637 | 0.97208  |  421 |   60 |
| master  | dual_risk_0.20__hgb_fp_risk_top80__hgb_fn_risk_top80   | dual_risk_shift     | hgb_fp_risk_top80+hgb_fn_risk_top80   |      0.922691 |       0.541343 | 0.896168 | 0.542915 |      0.451407 | 0.973941 |  429 |   56 |

## Combined Delta vs Reference

| scope             |   f1_reference |   f1_selected |   f1_delta |   f1_prior_80_reference |   f1_prior_80_selected |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|---------------:|--------------:|-----------:|------------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |       0.931381 |      0.932627 |   0.001246 |                0.939096 |               0.939827 |            0.000732 |             0.00443  |            0.00625  |         -3 |          0 |
| pooled_all_rows   |       0.909583 |      0.910046 |   0.000462 |                0.927625 |               0.927968 |            0.000344 |             0.002399 |            0.003046 |         -3 |          0 |
| master            |       0.900821 |      0.900821 |   0        |                0.921817 |               0.921817 |            0        |             0        |            0        |          0 |          0 |
| pah               |       0.940819 |      0.940819 |   0        |                0.927103 |               0.927103 |            0        |             0        |            0        |          0 |          0 |

## Interpretation

This run is exploratory. A promoted candidate should still be treated as a registry milestone only if the delta is stable under the selected guardrails and does not create an unacceptable FN increase.
