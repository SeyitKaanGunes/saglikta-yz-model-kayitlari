# MASTER Error-Region Balanced Candidate

- Reference run: `ensemble\alperen_04.06.2026-19.57_master_constrained`
- Exploration source: `analysis\alperen_04.06.2026-20.27_error_region_exploration`
- Materialized candidate: `blend_0.50__extra_profile_label`
- Scope: only MASTER changes; CFTR, KANSER, PAH stay locked from the reference run.
- Candidate is fold-safe OOF exploration output. It should be treated as a balanced milestone, not a final full-fit inference model until the same meta correction is trained for test-time use.

## Delta vs Reference

| scope             |   f1_reference |   f1_selected |    f1_delta |   f1_prior_80_reference |   f1_prior_80_selected |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|---------------:|--------------:|------------:|------------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |       0.928794 |      0.929126 | 0.000332692 |                0.937265 |               0.937712 |         0.000446858 |           0.00110272 |         -0.00255754 |          8 |        -12 |
| pooled_all_rows   |       0.907122 |      0.90811  | 0.000987617 |                0.925554 |               0.926862 |         0.00130775  |           0.00370958 |         -0.00812183 |          8 |        -12 |
| master            |       0.898647 |      0.899978 | 0.00133077  |                0.919976 |               0.921763 |         0.00178743  |           0.00441086 |         -0.0102302  |          8 |        -12 |
| pah               |       0.93921  |      0.93921  | 0           |                0.925496 |               0.925496 |         0           |           0          |          0          |          0 |          0 |

## Decision

This candidate improves MASTER and pooled F1@80/MCC@80 while reducing MASTER FN. It increases MASTER FP by 8 and lowers specificity by 0.01023, so it is a score-balanced alternative rather than a specificity-first replacement.