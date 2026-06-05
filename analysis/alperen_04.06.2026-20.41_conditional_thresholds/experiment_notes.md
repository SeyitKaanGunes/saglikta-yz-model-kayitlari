# Fold-Safe Conditional Threshold Search - alperen_04.06.2026-20.41_conditional_thresholds

## Decision

| panel   | recommendation                | selected_candidate                         |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:--------|:------------------------------|:-------------------------------------------|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| master  | keep_reference                | reference_current                          |            0        |             0        |                   0 |          0 |          0 |
| pah     | promote_conditional_threshold | categorical_missing_rate__q50__score_first |            0.001607 |             0.013666 |                   0 |          0 |         -1 |

## Top Candidates

| panel   | candidate                                          |   f1_prior_80 |   mcc_prior_80 |       f1 |      mcc |   specificity |   recall |   fp |   fn |
|:--------|:---------------------------------------------------|--------------:|---------------:|---------:|---------:|--------------:|---------:|-----:|-----:|
| master  | base_entropy__q75__score_first                     |      0.920879 |       0.557379 | 0.898372 | 0.568608 |      0.546036 | 0.950209 |  355 |  107 |
| master  | base_entropy__q75__balanced                        |      0.920316 |       0.558119 | 0.898256 | 0.570454 |      0.556266 | 0.946952 |  347 |  114 |
| master  | base_entropy__q75__specificity_guarded             |      0.920077 |       0.562109 | 0.898692 | 0.575703 |      0.571611 | 0.943229 |  335 |  122 |
| master  | missing_total_rate__q25__balanced                  |      0.919976 |       0.562104 | 0.898647 | 0.575846 |      0.57289  | 0.942764 |  334 |  123 |
| master  | missing_total_rate__q50__score_first               |      0.919976 |       0.562104 | 0.898647 | 0.575846 |      0.57289  | 0.942764 |  334 |  123 |
| master  | missing_total_rate__q50__balanced                  |      0.919976 |       0.562104 | 0.898647 | 0.575846 |      0.57289  | 0.942764 |  334 |  123 |
| master  | missing_total_rate__q50__specificity_guarded       |      0.919976 |       0.562104 | 0.898647 | 0.575846 |      0.57289  | 0.942764 |  334 |  123 |
| master  | missing_total_rate__q75__score_first               |      0.919976 |       0.562104 | 0.898647 | 0.575846 |      0.57289  | 0.942764 |  334 |  123 |
| master  | missing_total_rate__q75__balanced                  |      0.919976 |       0.562104 | 0.898647 | 0.575846 |      0.57289  | 0.942764 |  334 |  123 |
| master  | missing_total_rate__q75__specificity_guarded       |      0.919976 |       0.562104 | 0.898647 | 0.575846 |      0.57289  | 0.942764 |  334 |  123 |
| pah     | categorical_missing_rate__q50__score_first         |      0.927103 |       0.566178 | 0.940819 | 0.574032 |      0.370968 | 1        |   39 |    0 |
| pah     | categorical_missing_rate__q50__balanced            |      0.927103 |       0.566178 | 0.940819 | 0.574032 |      0.370968 | 1        |   39 |    0 |
| pah     | categorical_missing_rate__q50__specificity_guarded |      0.927103 |       0.566178 | 0.940819 | 0.574032 |      0.370968 | 1        |   39 |    0 |
| pah     | missing_cat_rate__q50__score_first                 |      0.927103 |       0.566178 | 0.940819 | 0.574032 |      0.370968 | 1        |   39 |    0 |
| pah     | missing_cat_rate__q50__balanced                    |      0.927103 |       0.566178 | 0.940819 | 0.574032 |      0.370968 | 1        |   39 |    0 |
| pah     | missing_cat_rate__q50__specificity_guarded         |      0.927103 |       0.566178 | 0.940819 | 0.574032 |      0.370968 | 1        |   39 |    0 |
| pah     | missing_total_rate__q25__score_first               |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |
| pah     | missing_total_rate__q25__balanced                  |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |
| pah     | missing_total_rate__q25__specificity_guarded       |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |
| pah     | missing_total_rate__q33_q66__score_first           |      0.925496 |       0.552512 | 0.93921  | 0.557859 |      0.370968 | 0.996774 |   39 |    1 |

## Combined Delta

| scope             |   f1_prior_80_delta |   mcc_prior_80_delta |   f1_delta |   mcc_delta |   specificity_delta |   fp_delta |   fn_delta |
|:------------------|--------------------:|---------------------:|-----------:|------------:|--------------------:|-----------:|-----------:|
| macro_equal_panel |            0.000402 |             0.003417 |   0.000402 |    0.004043 |                   0 |          0 |         -1 |
| pooled_all_rows   |            0.000185 |             0.000835 |   0.000185 |    0.000727 |                   0 |          0 |         -1 |
| master            |            0        |             0        |   0        |    0        |                   0 |          0 |          0 |
| pah               |            0.001607 |             0.013666 |   0.00161  |    0.016173 |                   0 |          0 |         -1 |
