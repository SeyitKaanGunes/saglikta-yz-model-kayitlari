# Error Region Exploration - alperen_04.06.2026-22.48_third_order_kanser_error_region_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Panels explored: `kanser`
- Method families: direct meta classifiers, probability/rank blends, uncertainty-band overlays, FP/FN risk shifts.
- Fold safety: each OOF correction is trained only on non-validation folds from the same panel.
- Primary simulated prior: `0.80` positive class.

## Decision

| panel   | recommendation   | selected_candidate   |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:--------|:-----------------|:---------------------|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| kanser  | keep_reference   | reference_current    |                   0 |                    0 |                   0 |          0 |          0 |

## Best Candidate Shortlist

| panel   | candidate                                 | method              | source            |   f1_prior_80 |   mcc_prior_80 |       f1 |      mcc |   specificity |   recall |   fp |   fn |
|:--------|:------------------------------------------|:--------------------|:------------------|--------------:|---------------:|---------:|---------:|--------------:|---------:|-----:|-----:|
| kanser  | overlay_0.41_0.59_0.70__extra_error_top80 | uncertainty_overlay | extra_error_top80 |      0.957461 |         0.7751 | 0.935484 | 0.778904 |      0.758333 | 0.973881 |   29 |    7 |
| kanser  | overlay_0.41_0.59_0.75__extra_error_top80 | uncertainty_overlay | extra_error_top80 |      0.957461 |         0.7751 | 0.935484 | 0.778904 |      0.758333 | 0.973881 |   29 |    7 |
| kanser  | overlay_0.41_0.59_0.80__extra_error_top80 | uncertainty_overlay | extra_error_top80 |      0.957461 |         0.7751 | 0.935484 | 0.778904 |      0.758333 | 0.973881 |   29 |    7 |
| kanser  | overlay_0.41_0.59_0.85__extra_error_top80 | uncertainty_overlay | extra_error_top80 |      0.957461 |         0.7751 | 0.935484 | 0.778904 |      0.758333 | 0.973881 |   29 |    7 |
| kanser  | overlay_0.41_0.59_0.90__extra_error_top80 | uncertainty_overlay | extra_error_top80 |      0.957461 |         0.7751 | 0.935484 | 0.778904 |      0.758333 | 0.973881 |   29 |    7 |
| kanser  | overlay_0.41_0.59_0.95__extra_error_top80 | uncertainty_overlay | extra_error_top80 |      0.957461 |         0.7751 | 0.935484 | 0.778904 |      0.758333 | 0.973881 |   29 |    7 |
| kanser  | overlay_0.41_0.59_1.00__extra_error_top80 | uncertainty_overlay | extra_error_top80 |      0.957461 |         0.7751 | 0.935484 | 0.778904 |      0.758333 | 0.973881 |   29 |    7 |
| kanser  | overlay_0.41_0.59_0.70__hgb_error_top80   | uncertainty_overlay | hgb_error_top80   |      0.957461 |         0.7751 | 0.935484 | 0.778904 |      0.758333 | 0.973881 |   29 |    7 |

## Combined Delta vs Reference

| scope             |   f1_reference |   f1_selected |   f1_delta |   f1_prior_80_reference |   f1_prior_80_selected |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|---------------:|--------------:|-----------:|------------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |       0.932627 |      0.932627 |          0 |                0.939827 |               0.939827 |                   0 |                    0 |                   0 |          0 |          0 |
| pooled_all_rows   |       0.910046 |      0.910046 |          0 |                0.927968 |               0.927968 |                   0 |                    0 |                   0 |          0 |          0 |
| master            |       0.900821 |      0.900821 |          0 |                0.921817 |               0.921817 |                   0 |                    0 |                   0 |          0 |          0 |
| pah               |       0.940819 |      0.940819 |          0 |                0.927103 |               0.927103 |                   0 |                    0 |                   0 |          0 |          0 |

## Interpretation

This run is exploratory. A promoted candidate should still be treated as a registry milestone only if the delta is stable under the selected guardrails and does not create an unacceptable FN increase.
