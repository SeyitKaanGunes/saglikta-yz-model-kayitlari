# Error Region Exploration - alperen_04.06.2026-20.27s123_error_region_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-19.57_master_constrained`
- Panels explored: `master`
- Method families: direct meta classifiers, probability/rank blends, uncertainty-band overlays, FP/FN risk shifts.
- Fold safety: each OOF correction is trained only on non-validation folds from the same panel.
- Primary simulated prior: `0.80` positive class.

## Decision

| panel   | recommendation               | selected_candidate                          |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:--------|:-----------------------------|:--------------------------------------------|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| master  | promote_score_jump_candidate | overlay_0.35_0.65_0.60__extra_profile_label |            0.002319 |             0.000962 |           -0.029412 |         23 |        -23 |

## Best Candidate Shortlist

| panel   | candidate                          | method            | source            |   f1_prior_80 |   mcc_prior_80 |       f1 |      mcc |   specificity |   recall |   fp |   fn |
|:--------|:-----------------------------------|:------------------|:------------------|--------------:|---------------:|---------:|---------:|--------------:|---------:|-----:|-----:|
| master  | single__extra_error_top80          | single_meta       | extra_error_top80 |      0.924705 |       0.555933 | 0.898756 | 0.556968 |      0.465473 | 0.974872 |  418 |   54 |
| master  | blend_1.00__extra_error_top80      | probability_blend | extra_error_top80 |      0.924705 |       0.555933 | 0.898756 | 0.556968 |      0.465473 | 0.974872 |  418 |   54 |
| master  | rank_blend_1.00__extra_error_top80 | rank_blend        | extra_error_top80 |      0.924705 |       0.555933 | 0.898756 | 0.556968 |      0.465473 | 0.974872 |  418 |   54 |
| master  | rank_blend_0.70__extra_error_top80 | rank_blend        | extra_error_top80 |      0.924694 |       0.557139 | 0.899012 | 0.558866 |      0.471867 | 0.973476 |  413 |   57 |
| master  | blend_0.70__extra_error_top80      | probability_blend | extra_error_top80 |      0.924262 |       0.55521  | 0.898688 | 0.557621 |      0.474425 | 0.97208  |  411 |   60 |
| master  | rank_blend_0.50__extra_error_top80 | rank_blend        | extra_error_top80 |      0.923663 |       0.555079 | 0.898682 | 0.559419 |      0.488491 | 0.967892 |  400 |   69 |
| master  | blend_0.50__extra_error_top80      | probability_blend | extra_error_top80 |      0.923577 |       0.553414 | 0.898382 | 0.55734  |      0.483376 | 0.968823 |  404 |   67 |
| master  | rank_blend_0.50__extra_label_top80 | rank_blend        | extra_label_top80 |      0.923171 |       0.554026 | 0.898463 | 0.559378 |      0.494885 | 0.965565 |  395 |   74 |

## Combined Delta vs Reference

| scope             |   f1_reference |   f1_selected |   f1_delta |   f1_prior_80_reference |   f1_prior_80_selected |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|---------------:|--------------:|-----------:|------------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |       0.928794 |      0.92905  |   0.000256 |                0.937265 |               0.937845 |            0.00058  |             0.00024  |           -0.007353 |         23 |        -23 |
| pooled_all_rows   |       0.907122 |      0.90784  |   0.000717 |                0.925554 |               0.927182 |            0.001627 |             0.001207 |           -0.02335  |         23 |        -23 |
| master            |       0.898647 |      0.899671 |   0.001024 |                0.919976 |               0.922294 |            0.002319 |             0.000962 |           -0.029412 |         23 |        -23 |
| pah               |       0.93921  |      0.93921  |   0        |                0.925496 |               0.925496 |            0        |             0        |            0        |          0 |          0 |

## Interpretation

This run is exploratory. A promoted candidate should still be treated as a registry milestone only if the delta is stable under the selected guardrails and does not create an unacceptable FN increase.
