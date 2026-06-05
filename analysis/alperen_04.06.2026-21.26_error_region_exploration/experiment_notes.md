# Error Region Exploration - alperen_04.06.2026-21.26_error_region_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-20.41_error_region_conditional_combo`
- Panels explored: `cftr,kanser,master,pah`
- Method families: direct meta classifiers, probability/rank blends, uncertainty-band overlays, FP/FN risk shifts.
- Fold safety: each OOF correction is trained only on non-validation folds from the same panel.
- Primary simulated prior: `0.80` positive class.

## Decision

| panel   | recommendation               | selected_candidate                          |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:--------|:-----------------------------|:--------------------------------------------|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| cftr    | keep_reference               | reference_current                           |            0        |             0        |            0        |          0 |          0 |
| kanser  | promote_balanced_candidate   | overlay_0.40_0.60_0.35__hgb_label_top80     |            0.000988 |             0.008609 |            0.025    |         -3 |          1 |
| master  | promote_balanced_candidate   | overlay_0.40_0.60_0.85__extra_profile_label |           -4e-06    |             0.006906 |            0.021739 |        -17 |         10 |
| pah     | promote_score_jump_candidate | blend_0.15__logistic_profile_label          |            0.001607 |             0.013666 |            0        |          0 |         -1 |

## Best Candidate Shortlist

| panel   | candidate                                              | method              | source                                |   f1_prior_80 |   mcc_prior_80 |       f1 |      mcc |   specificity |   recall |   fp |   fn |
|:--------|:-------------------------------------------------------|:--------------------|:--------------------------------------|--------------:|---------------:|---------:|---------:|--------------:|---------:|-----:|-----:|
| cftr    | blend_0.15__logistic_profile_label                     | probability_blend   | logistic_profile_label                |      0.953908 |       0.779325 | 0.955056 | 0.774598 |      0.857143 | 0.944444 |    3 |    5 |
| cftr    | rank_blend_0.15__logistic_profile_label                | rank_blend          | logistic_profile_label                |      0.953908 |       0.779325 | 0.955056 | 0.774598 |      0.857143 | 0.944444 |    3 |    5 |
| cftr    | blend_0.30__logistic_profile_label                     | probability_blend   | logistic_profile_label                |      0.953908 |       0.779325 | 0.955056 | 0.774598 |      0.857143 | 0.944444 |    3 |    5 |
| cftr    | rank_blend_0.30__logistic_profile_label                | rank_blend          | logistic_profile_label                |      0.953908 |       0.779325 | 0.955056 | 0.774598 |      0.857143 | 0.944444 |    3 |    5 |
| cftr    | rank_blend_0.50__logistic_profile_label                | rank_blend          | logistic_profile_label                |      0.953908 |       0.779325 | 0.955056 | 0.774598 |      0.857143 | 0.944444 |    3 |    5 |
| cftr    | rank_blend_0.70__logistic_profile_label                | rank_blend          | logistic_profile_label                |      0.953908 |       0.779325 | 0.955056 | 0.774598 |      0.857143 | 0.944444 |    3 |    5 |
| cftr    | overlay_0.30_0.70_0.35__logistic_profile_label         | uncertainty_overlay | logistic_profile_label                |      0.953908 |       0.779325 | 0.955056 | 0.774598 |      0.857143 | 0.944444 |    3 |    5 |
| cftr    | overlay_0.35_0.65_0.35__logistic_profile_label         | uncertainty_overlay | logistic_profile_label                |      0.953908 |       0.779325 | 0.955056 | 0.774598 |      0.857143 | 0.944444 |    3 |    5 |
| kanser  | overlay_0.40_0.60_0.35__hgb_label_top80                | uncertainty_overlay | hgb_label_top80                       |      0.950669 |       0.736203 | 0.925267 | 0.740902 |      0.716667 | 0.970149 |   34 |    8 |
| kanser  | rank_blend_0.70__hgb_profile_label                     | rank_blend          | hgb_profile_label                     |      0.950624 |       0.731334 | 0.922535 | 0.729494 |      0.683333 | 0.977612 |   38 |    6 |
| kanser  | overlay_0.40_0.60_0.60__hgb_label_top80                | uncertainty_overlay | hgb_label_top80                       |      0.949718 |       0.733087 | 0.925    | 0.740579 |      0.725    | 0.966418 |   33 |    9 |
| kanser  | overlay_0.40_0.60_0.85__hgb_label_top80                | uncertainty_overlay | hgb_label_top80                       |      0.949718 |       0.733087 | 0.925    | 0.740579 |      0.725    | 0.966418 |   33 |    9 |
| kanser  | overlay_0.40_0.60_1.00__hgb_label_top80                | uncertainty_overlay | hgb_label_top80                       |      0.949718 |       0.733087 | 0.925    | 0.740579 |      0.725    | 0.966418 |   33 |    9 |
| kanser  | blend_0.50__extra_profile_label                        | probability_blend   | extra_profile_label                   |      0.949699 |       0.730192 | 0.923623 | 0.734589 |      0.708333 | 0.970149 |   35 |    8 |
| kanser  | blend_0.70__extra_profile_label                        | probability_blend   | extra_profile_label                   |      0.949699 |       0.730192 | 0.923623 | 0.734589 |      0.708333 | 0.970149 |   35 |    8 |
| kanser  | overlay_0.30_0.70_0.60__extra_profile_label            | uncertainty_overlay | extra_profile_label                   |      0.949699 |       0.730192 | 0.923623 | 0.734589 |      0.708333 | 0.970149 |   35 |    8 |
| master  | blend_0.30__hgb_error_top80                            | probability_blend   | hgb_error_top80                       |      0.923411 |       0.555285 | 0.898701 | 0.560438 |      0.494885 | 0.966031 |  395 |   73 |
| master  | blend_0.50__hgb_profile_label                          | probability_blend   | hgb_profile_label                     |      0.923211 |       0.549631 | 0.897695 | 0.553144 |      0.475703 | 0.969753 |  410 |   65 |
| master  | rank_blend_0.30__hgb_error_top80                       | rank_blend          | hgb_error_top80                       |      0.923116 |       0.554701 | 0.89857  | 0.560447 |      0.498721 | 0.964635 |  392 |   76 |
| master  | blend_0.15__logistic_label_top80                       | probability_blend   | logistic_label_top80                  |      0.922594 |       0.563332 | 0.899803 | 0.572954 |      0.539642 | 0.954863 |  360 |   97 |
| master  | rank_blend_0.70__logistic_label_top80                  | rank_blend          | logistic_label_top80                  |      0.922523 |       0.55367  | 0.898305 | 0.560563 |      0.506394 | 0.961843 |  386 |   82 |
| master  | rank_blend_0.50__logistic_label_top80                  | rank_blend          | logistic_label_top80                  |      0.922353 |       0.555972 | 0.898627 | 0.563972 |      0.517903 | 0.959051 |  377 |   88 |
| master  | overlay_0.40_0.60_1.00__extra_error_top80              | uncertainty_overlay | extra_error_top80                     |      0.922336 |       0.570638 | 0.900773 | 0.582646 |      0.567775 | 0.948348 |  338 |  111 |
| master  | dual_risk_0.20__extra_fp_risk_top80__hgb_fn_risk_top80 | dual_risk_shift     | extra_fp_risk_top80+hgb_fn_risk_top80 |      0.922328 |       0.537622 | 0.89549  | 0.538759 |      0.443734 | 0.974872 |  435 |   54 |
| pah     | blend_0.15__logistic_profile_label                     | probability_blend   | logistic_profile_label                |      0.927103 |       0.566178 | 0.940819 | 0.574032 |      0.370968 | 1        |   39 |    0 |
| pah     | rank_blend_0.30__extra_profile_label                   | rank_blend          | extra_profile_label                   |      0.927103 |       0.566178 | 0.940819 | 0.574032 |      0.370968 | 1        |   39 |    0 |
| pah     | single__extra_label_top80                              | single_meta         | extra_label_top80                     |      0.925996 |       0.55914  | 0.938462 | 0.55737  |      0.435484 | 0.983871 |   35 |    5 |
| pah     | blend_0.50__extra_label_top80                          | probability_blend   | extra_label_top80                     |      0.925996 |       0.55914  | 0.938462 | 0.55737  |      0.435484 | 0.983871 |   35 |    5 |
| pah     | blend_0.70__extra_label_top80                          | probability_blend   | extra_label_top80                     |      0.925996 |       0.55914  | 0.938462 | 0.55737  |      0.435484 | 0.983871 |   35 |    5 |
| pah     | blend_1.00__extra_label_top80                          | probability_blend   | extra_label_top80                     |      0.925996 |       0.55914  | 0.938462 | 0.55737  |      0.435484 | 0.983871 |   35 |    5 |
| pah     | rank_blend_1.00__extra_label_top80                     | rank_blend          | extra_label_top80                     |      0.925996 |       0.55914  | 0.938462 | 0.55737  |      0.435484 | 0.983871 |   35 |    5 |
| pah     | single__extra_error_top80                              | single_meta         | extra_error_top80                     |      0.925996 |       0.55914  | 0.938462 | 0.55737  |      0.435484 | 0.983871 |   35 |    5 |

## Combined Delta vs Reference

| scope             |   f1_reference |   f1_selected |   f1_delta |   f1_prior_80_reference |   f1_prior_80_selected |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|---------------:|--------------:|-----------:|------------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |       0.929529 |      0.930519 |   0.00099  |                0.938114 |               0.93836  |            0.000246 |             0.003879 |            0.011685 |        -20 |         11 |
| pooled_all_rows   |       0.908294 |      0.909337 |   0.001043 |                0.927047 |               0.927298 |            0.000251 |             0.006743 |            0.020305 |        -20 |         11 |
| master            |       0.899978 |      0.900933 |   0.000955 |                0.921763 |               0.921759 |           -4e-06    |             0.006906 |            0.021739 |        -17 |         10 |
| pah               |       0.940819 |      0.940819 |   0        |                0.927103 |               0.927103 |            0        |             0        |            0        |          0 |          0 |

## Interpretation

This run is exploratory. A promoted candidate should still be treated as a registry milestone only if the delta is stable under the selected guardrails and does not create an unacceptable FN increase.
