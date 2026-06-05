# Fine Overlay MCC Candidate

- Source exploration: `analysis\alperen_04.06.2026-21.45_error_region_exploration`
- Baseline used by exploration: `ensemble/alperen_04.06.2026-20.41_error_region_conditional_combo`
- KANSER and MASTER use fine-grid uncertainty overlays. CFTR and PAH remain from 20.41.

## Delta vs 21.26 Current Main Candidate

| scope             |   f1_prior_80_delta_vs_21_26 |   mcc_prior_80_delta_vs_21_26 |   f1_delta_vs_21_26 |   mcc_delta_vs_21_26 |   specificity_delta_vs_21_26 |   fp_delta_vs_21_26 |   fn_delta_vs_21_26 |
|:------------------|-----------------------------:|------------------------------:|--------------------:|---------------------:|-----------------------------:|--------------------:|--------------------:|
| macro_equal_panel |                  0.000736185 |                   0.00357956  |         0.000861686 |          0.00292611  |                   0.00112425 |                   2 |                  -3 |
| pooled_all_rows   |                  0.000326726 |                   0.000909805 |         0.000246074 |          0.000557001 |                  -0.00203046 |                   2 |                  -3 |
| cftr              |                  0           |                   0           |         0           |          0           |                   0          |                   0 |                   0 |
| kanser            |                  0.00288646  |                   0.0153085   |         0.00355872  |          0.0130148   |                   0.00833333 |                  -1 |                  -1 |
| master            |                  5.82787e-05 |                  -0.0009902   |        -0.000111974 |         -0.00131031  |                  -0.00383632 |                   3 |                  -2 |
| pah               |                  0           |                   0           |         0           |          0           |                   0          |                   0 |                   0 |

## Delta vs 19.57 Specificity-First Candidate

| scope             |   f1_prior_80_delta_vs_19_57 |   mcc_prior_80_delta_vs_19_57 |   f1_delta_vs_19_57 |   mcc_delta_vs_19_57 |   specificity_delta_vs_19_57 |   fp_delta_vs_19_57 |   fn_delta_vs_19_57 |
|:------------------|-----------------------------:|------------------------------:|--------------------:|---------------------:|-----------------------------:|--------------------:|--------------------:|
| macro_equal_panel |                   0.00183076 |                     0.0119776 |          0.00258691 |           0.0127904  |                   0.0102515  |                 -10 |                  -5 |
| pooled_all_rows   |                   0.00207036 |                     0.0122241 |          0.00246116 |           0.0117657  |                   0.0101523  |                 -10 |                  -5 |
| cftr              |                   0          |                     0         |          0          |           0          |                   0          |                   0 |                   0 |
| kanser            |                   0.00387442 |                     0.0239171 |          0.00656414 |           0.0251182  |                   0.0333333  |                  -4 |                   0 |
| master            |                   0.0018419  |                     0.0103271 |          0.0021738  |           0.00987064 |                   0.00767263 |                  -6 |                  -4 |
| pah               |                   0.00160673 |                     0.0136662 |          0.0016097  |           0.0161729  |                   0          |                   0 |                  -1 |

## Decision

This candidate improves over 21.26 on KANSER and overall pooled/macro metrics, while trading MASTER-specific MCC slightly for fewer MASTER FN. It is the new strongest balanced/MCC candidate unless a stricter MASTER-only MCC objective is preferred.