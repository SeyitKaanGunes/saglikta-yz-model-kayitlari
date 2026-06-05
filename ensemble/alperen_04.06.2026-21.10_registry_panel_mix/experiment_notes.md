# Registry Panel Mix Search - alperen_04.06.2026-21.10_registry_panel_mix

- Baseline: `ensemble\alperen_04.06.2026-20.41_error_region_conditional_combo`
- Selected objective: `score_first`
- Usable registry sources: `58`
- Candidate score rows: `696`

## Objective Summary

| objective   |   pooled_f1_prior_80_delta |   pooled_mcc_prior_80_delta |   macro_f1_prior_80_delta |   macro_mcc_prior_80_delta |   fp_delta |   fn_delta |
|:------------|---------------------------:|----------------------------:|--------------------------:|---------------------------:|-----------:|-----------:|
| score_first |                    9.8e-05 |                   -0.000628 |                 -0.000301 |                  -0.003365 |          4 |         -3 |
| balanced    |                    9.8e-05 |                   -0.000628 |                 -0.000301 |                  -0.003365 |          4 |         -3 |
| mcc_first   |                    9.8e-05 |                   -0.000628 |                 -0.000301 |                  -0.003365 |          4 |         -3 |

## Selected Panel Sources

| panel   | source                                                     | strategy       |   threshold |   f1_prior_80 |   mcc_prior_80 |       f1 |      mcc |   specificity |   recall |   fp |   fn |
|:--------|:-----------------------------------------------------------|:---------------|------------:|--------------:|---------------:|---------:|---------:|--------------:|---------:|-----:|-----:|
| cftr    | analysis/alperen_04.06.2026-20.27_error_region_exploration | best_f1_prior  |    0.5      |      0.953908 |       0.779325 | 0.955056 | 0.774598 |      0.857143 | 0.944444 |    3 |    5 |
| kanser  | analysis/alperen_04.06.2026-20.27_error_region_exploration | best_f1_prior  |    0.390898 |      0.949681 |       0.727594 | 0.922261 | 0.728799 |      0.691667 | 0.973881 |   37 |    7 |
| master  | analysis/alperen_04.06.2026-20.27_error_region_exploration | best_mcc_prior |    0.306393 |      0.922165 |       0.566719 | 0.900154 | 0.57804  |      0.557545 | 0.950209 |  346 |  107 |
| pah     | analysis/alperen_04.06.2026-20.27_error_region_exploration | best_f1_prior  |    0.022301 |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |

## Delta vs Baseline

| scope             |   f1_prior_80_delta |   mcc_prior_80_delta |   f1_delta |   mcc_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|--------------------:|---------------------:|-----------:|------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |           -0.000301 |            -0.003365 |  -0.000358 |   -0.004152 |           -0.001279 |          4 |         -3 |
| pooled_all_rows   |            9.8e-05  |            -0.000628 |  -6e-05    |   -0.001012 |           -0.004061 |          4 |         -3 |
| cftr              |            0        |             0        |   0        |    0        |            0        |          0 |          0 |
| kanser            |            0        |             0        |   0        |    0        |            0        |          0 |          0 |
| master            |            0.000402 |             0.000205 |   0.000176 |   -0.000435 |           -0.005115 |          4 |         -4 |
| pah               |           -0.001607 |            -0.013666 |  -0.00161  |   -0.016173 |            0        |          0 |          1 |
