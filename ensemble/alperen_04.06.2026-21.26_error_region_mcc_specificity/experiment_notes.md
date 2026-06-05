# Error-Region MCC/Specificity Candidate

- Source exploration: `analysis\alperen_04.06.2026-21.26_error_region_exploration`
- Reference for primary comparison: `ensemble/alperen_04.06.2026-20.41_error_region_conditional_combo`
- CFTR is unchanged. KANSER and MASTER use uncertainty-overlay error-region candidates. PAH remains effectively unchanged vs 20.41.

## Delta vs 20.41 Combo

| scope             |   f1_prior_80_delta |   mcc_prior_80_delta |    f1_delta |   mcc_delta |   specificity_delta |   recall_delta |   fp_delta |   fn_delta |
|:------------------|--------------------:|---------------------:|------------:|------------:|--------------------:|---------------:|-----------:|-----------:|
| macro_equal_panel |         0.000246036 |           0.00387879 | 0.000990105 |  0.00516361 |           0.0116848 |    -0.00209617 |        -20 |         11 |
| pooled_all_rows   |         0.000251233 |           0.00674272 | 0.0010434   |  0.00816635 |           0.0203046 |    -0.00390486 |        -20 |         11 |
| cftr              |         0           |           0          | 0           |  0          |           0         |     0          |          0 |          0 |
| kanser            |         0.000987958 |           0.00860868 | 0.00300542  |  0.0121034  |           0.025     |    -0.00373134 |         -3 |          1 |
| master            |        -3.81327e-06 |           0.00690648 | 0.000954999 |  0.00855104 |           0.0217391 |    -0.00465333 |        -17 |         10 |
| pah               |         0           |           0          | 0           |  0          |           0         |     0          |          0 |          0 |

## Delta vs 19.57 Specificity-First Candidate

| scope             |   f1_prior_80_delta_vs_19_57 |   mcc_prior_80_delta_vs_19_57 |   f1_delta_vs_19_57 |   mcc_delta_vs_19_57 |   specificity_delta_vs_19_57 |   fp_delta_vs_19_57 |   fn_delta_vs_19_57 |
|:------------------|-----------------------------:|------------------------------:|--------------------:|---------------------:|-----------------------------:|--------------------:|--------------------:|
| macro_equal_panel |                  0.00109458  |                    0.00839805 |          0.00172522 |           0.00986433 |                   0.00912724 |                 -12 |                  -2 |
| pooled_all_rows   |                  0.00174363  |                    0.0113143  |          0.00221509 |           0.0112087  |                   0.0121827  |                 -12 |                  -2 |
| cftr              |                  0           |                    0          |          0          |           0          |                   0          |                   0 |                   0 |
| kanser            |                  0.000987958 |                    0.00860868 |          0.00300542 |           0.0121034  |                   0.025      |                  -3 |                   1 |
| master            |                  0.00178362  |                    0.0113173  |          0.00228577 |           0.011181   |                   0.011509   |                  -9 |                  -2 |
| pah               |                  0.00160673  |                    0.0136662  |          0.0016097  |           0.0161729  |                   0          |                   0 |                  -1 |

## Decision

This candidate is not a pure F1 jump. It is the strongest MCC/specificity-oriented exploration result so far: compared with 20.41 it reduces FP by 20 and improves pooled MCC@80 by 0.006743, while increasing FN by 11. Compared with 19.57 it still improves pooled F1@80 and MCC@80 and reduces total FN by 2, with 12 additional FP.