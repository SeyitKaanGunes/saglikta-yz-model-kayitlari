# Error Region Exploration - alperen_04.06.2026-20.27s07_error_region_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-19.57_master_constrained`
- Panels explored: `master`
- Method families: direct meta classifiers, probability/rank blends, uncertainty-band overlays, FP/FN risk shifts.
- Fold safety: each OOF correction is trained only on non-validation folds from the same panel.
- Primary simulated prior: `0.80` positive class.

## Decision

| panel   | recommendation               | selected_candidate              |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:--------|:-----------------------------|:--------------------------------|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| master  | promote_score_jump_candidate | blend_0.70__extra_profile_label |            0.002061 |             0.001698 |           -0.023018 |         18 |        -19 |

## Best Candidate Shortlist

| panel   | candidate                                 | method              | source            |   f1_prior_80 |   mcc_prior_80 |       f1 |      mcc |   specificity |   recall |   fp |   fn |
|:--------|:------------------------------------------|:--------------------|:------------------|--------------:|---------------:|---------:|---------:|--------------:|---------:|-----:|-----:|
| master  | blend_0.70__extra_error_top80             | probability_blend   | extra_error_top80 |      0.924238 |       0.557899 | 0.899201 | 0.561608 |      0.487212 | 0.969288 |  401 |   66 |
| master  | rank_blend_0.70__extra_error_top80        | rank_blend          | extra_error_top80 |      0.924195 |       0.557084 | 0.899051 | 0.560581 |      0.484655 | 0.969753 |  403 |   65 |
| master  | rank_blend_0.50__extra_error_top80        | rank_blend          | extra_error_top80 |      0.924043 |       0.557426 | 0.899114 | 0.561557 |      0.48977  | 0.968357 |  399 |   68 |
| master  | single__extra_label_top80                 | single_meta         | extra_label_top80 |      0.92381  |       0.549963 | 0.897705 | 0.551489 |      0.461637 | 0.973941 |  421 |   56 |
| master  | blend_1.00__extra_label_top80             | probability_blend   | extra_label_top80 |      0.92381  |       0.549963 | 0.897705 | 0.551489 |      0.461637 | 0.973941 |  421 |   56 |
| master  | rank_blend_1.00__extra_label_top80        | rank_blend          | extra_label_top80 |      0.92381  |       0.549963 | 0.897705 | 0.551489 |      0.461637 | 0.973941 |  421 |   56 |
| master  | rank_blend_0.70__extra_label_top80        | rank_blend          | extra_label_top80 |      0.923419 |       0.5488   | 0.89753  | 0.551233 |      0.466752 | 0.97208  |  417 |   60 |
| master  | overlay_0.35_0.65_0.60__extra_label_top80 | uncertainty_overlay | extra_label_top80 |      0.923407 |       0.550137 | 0.897784 | 0.55322  |      0.473146 | 0.970684 |  412 |   63 |

## Combined Delta vs Reference

| scope             |   f1_reference |   f1_selected |   f1_delta |   f1_prior_80_reference |   f1_prior_80_selected |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|---------------:|--------------:|-----------:|------------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |       0.928794 |      0.929055 |   0.000261 |                0.937265 |               0.93778  |            0.000515 |             0.000425 |           -0.005754 |         18 |        -19 |
| pooled_all_rows   |       0.907122 |      0.907868 |   0.000746 |                0.925554 |               0.927014 |            0.00146  |             0.001717 |           -0.018274 |         18 |        -19 |
| master            |       0.898647 |      0.899692 |   0.001045 |                0.919976 |               0.922037 |            0.002061 |             0.001698 |           -0.023018 |         18 |        -19 |
| pah               |       0.93921  |      0.93921  |   0        |                0.925496 |               0.925496 |            0        |             0        |            0        |          0 |          0 |

## Interpretation

This run is exploratory. A promoted candidate should still be treated as a registry milestone only if the delta is stable under the selected guardrails and does not create an unacceptable FN increase.
