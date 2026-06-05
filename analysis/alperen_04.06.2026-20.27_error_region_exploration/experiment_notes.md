# Error Region Exploration - alperen_04.06.2026-20.27_error_region_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-19.57_master_constrained`
- Panels explored: `master,pah`
- Method families: direct meta classifiers, probability/rank blends, uncertainty-band overlays, FP/FN risk shifts.
- Fold safety: each OOF correction is trained only on non-validation folds from the same panel.
- Primary simulated prior: `0.80` positive class.

## Decision

| panel   | recommendation               | selected_candidate              |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:--------|:-----------------------------|:--------------------------------|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| master  | promote_score_jump_candidate | blend_0.70__extra_profile_label |            0.002189 |             0.004616 |           -0.015345 |         12 |        -16 |
| pah     | keep_reference               | reference_current               |            0        |             0        |            0        |          0 |          0 |

## Best Candidate Shortlist

| panel   | candidate                                      | method              | source                 |   f1_prior_80 |   mcc_prior_80 |       f1 |      mcc |   specificity |   recall |   fp |   fn |
|:--------|:-----------------------------------------------|:--------------------|:-----------------------|--------------:|---------------:|---------:|---------:|--------------:|---------:|-----:|-----:|
| master  | blend_0.70__extra_label_top80                  | probability_blend   | extra_label_top80      |      0.924109 |       0.555467 | 0.898751 | 0.558537 |      0.47954  | 0.970684 |  407 |   63 |
| master  | rank_blend_0.70__extra_label_top80             | rank_blend          | extra_label_top80      |      0.924109 |       0.555467 | 0.898751 | 0.558537 |      0.47954  | 0.970684 |  407 |   63 |
| master  | rank_blend_0.50__extra_error_top80             | rank_blend          | extra_error_top80      |      0.923522 |       0.554017 | 0.898488 | 0.558358 |      0.487212 | 0.967892 |  401 |   69 |
| master  | blend_0.70__extra_error_top80                  | probability_blend   | extra_error_top80      |      0.923466 |       0.554641 | 0.898595 | 0.559391 |      0.491049 | 0.966961 |  398 |   71 |
| master  | overlay_0.35_0.65_1.00__extra_error_top80      | uncertainty_overlay | extra_error_top80      |      0.923342 |       0.557505 | 0.899067 | 0.563645 |      0.505115 | 0.963704 |  387 |   78 |
| master  | overlay_0.35_0.65_0.60__extra_label_top80      | uncertainty_overlay | extra_label_top80      |      0.923266 |       0.549067 | 0.89759  | 0.552154 |      0.471867 | 0.970684 |  413 |   63 |
| master  | rank_blend_0.50__extra_label_top80             | rank_blend          | extra_label_top80      |      0.923086 |       0.552308 | 0.898162 | 0.557261 |      0.48977  | 0.966496 |  399 |   72 |
| master  | blend_0.50__extra_error_top80                  | probability_blend   | extra_error_top80      |      0.922932 |       0.552771 | 0.898224 | 0.558321 |      0.494885 | 0.9651   |  395 |   75 |
| pah     | rank_blend_0.15__logistic_profile_label        | rank_blend          | logistic_profile_label |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |
| pah     | overlay_0.30_0.70_0.35__logistic_profile_label | uncertainty_overlay | logistic_profile_label |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |
| pah     | overlay_0.30_0.70_0.60__logistic_profile_label | uncertainty_overlay | logistic_profile_label |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |
| pah     | overlay_0.30_0.70_0.85__logistic_profile_label | uncertainty_overlay | logistic_profile_label |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |
| pah     | overlay_0.30_0.70_1.00__logistic_profile_label | uncertainty_overlay | logistic_profile_label |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |
| pah     | overlay_0.35_0.65_0.35__logistic_profile_label | uncertainty_overlay | logistic_profile_label |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |
| pah     | overlay_0.35_0.65_0.60__logistic_profile_label | uncertainty_overlay | logistic_profile_label |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |
| pah     | overlay_0.35_0.65_0.85__logistic_profile_label | uncertainty_overlay | logistic_profile_label |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |

## Combined Delta vs Reference

| scope             |   f1_reference |   f1_selected |   f1_delta |   f1_prior_80_reference |   f1_prior_80_selected |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|---------------:|--------------:|-----------:|------------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |       0.928794 |      0.92917  |   0.000377 |                0.937265 |               0.937812 |            0.000547 |             0.001154 |           -0.003836 |         12 |        -16 |
| pooled_all_rows   |       0.907122 |      0.908234 |   0.001111 |                0.925554 |               0.927144 |            0.00159  |             0.003944 |           -0.012183 |         12 |        -16 |
| master            |       0.898647 |      0.900154 |   0.001507 |                0.919976 |               0.922165 |            0.002189 |             0.004616 |           -0.015345 |         12 |        -16 |
| pah               |       0.93921  |      0.93921  |   0        |                0.925496 |               0.925496 |            0        |             0        |            0        |          0 |          0 |

## Interpretation

This run is exploratory. A promoted candidate should still be treated as a registry milestone only if the delta is stable under the selected guardrails and does not create an unacceptable FN increase.
