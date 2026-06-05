# Error-Region + Conditional Threshold Combo

- Reference run: `ensemble\alperen_04.06.2026-19.57_master_constrained`
- MASTER component: `ensemble\alperen_04.06.2026-20.27_master_error_region_balanced`
- PAH component: `analysis\alperen_04.06.2026-20.41_conditional_thresholds`
- CFTR and KANSER remain locked from the reference run.
- MASTER uses the score-balanced error-region meta blend. PAH uses fold-safe conditional thresholding on categorical missingness.

## Delta vs Reference

| scope             |   f1_reference |   f1_selected |    f1_delta |   f1_prior_80_reference |   f1_prior_80_selected |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|---------------:|--------------:|------------:|------------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |       0.928794 |      0.929529 | 0.000735117 |                0.937265 |               0.938114 |         0.000848542 |           0.00451926 |         -0.00255754 |          8 |        -13 |
| pooled_all_rows   |       0.907122 |      0.908294 | 0.00117168  |                0.925554 |               0.927047 |         0.0014924   |           0.00457155 |         -0.00812183 |          8 |        -13 |
| master            |       0.898647 |      0.899978 | 0.00133077  |                0.919976 |               0.921763 |         0.00178743  |           0.00441086 |         -0.0102302  |          8 |        -12 |
| pah               |       0.93921  |      0.940819 | 0.0016097   |                0.925496 |               0.927103 |         0.00160673  |           0.0136662  |          0          |          0 |         -1 |

## Decision

This is the strongest balanced exploration combo so far: pooled F1@80 and MCC@80 improve, macro MCC@80 improves, and total FN decreases by 13. The cost is 8 additional FP from MASTER and a MASTER specificity drop inherited from the error-region component.