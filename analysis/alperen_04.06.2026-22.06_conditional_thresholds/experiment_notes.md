# Fold-Safe Conditional Threshold Search - alperen_04.06.2026-22.06_conditional_thresholds

## Decision

| panel   | recommendation   | selected_candidate   |   f1_prior_80_delta |   mcc_prior_80_delta |   specificity_delta |   fp_delta |   fn_delta |
|:--------|:-----------------|:---------------------|--------------------:|---------------------:|--------------------:|-----------:|-----------:|
| cftr    | keep_reference   | reference_current    |                   0 |                    0 |                   0 |          0 |          0 |
| kanser  | keep_reference   | reference_current    |                   0 |                    0 |                   0 |          0 |          0 |
| master  | keep_reference   | reference_current    |                   0 |                    0 |                   0 |          0 |          0 |
| pah     | keep_reference   | reference_current    |                   0 |                    0 |                   0 |          0 |          0 |

## Top Candidates

| panel   | candidate                                          |   f1_prior_80 |   mcc_prior_80 |       f1 |      mcc |   specificity |   recall |   fp |   fn |
|:--------|:---------------------------------------------------|--------------:|---------------:|---------:|---------:|--------------:|---------:|-----:|-----:|
| cftr    | categorical_missing_rate__q25__score_first         |      0.948207 |       0.745241 | 0.949721 | 0.74076  |      0.809524 | 0.944444 |    4 |    5 |
| cftr    | categorical_missing_rate__q25__balanced            |      0.948207 |       0.745241 | 0.949721 | 0.74076  |      0.809524 | 0.944444 |    4 |    5 |
| cftr    | categorical_missing_rate__q25__specificity_guarded |      0.948207 |       0.745241 | 0.949721 | 0.74076  |      0.809524 | 0.944444 |    4 |    5 |
| cftr    | categorical_missing_rate__q50__score_first         |      0.948207 |       0.745241 | 0.949721 | 0.74076  |      0.809524 | 0.944444 |    4 |    5 |
| cftr    | categorical_missing_rate__q50__balanced            |      0.948207 |       0.745241 | 0.949721 | 0.74076  |      0.809524 | 0.944444 |    4 |    5 |
| cftr    | categorical_missing_rate__q50__specificity_guarded |      0.948207 |       0.745241 | 0.949721 | 0.74076  |      0.809524 | 0.944444 |    4 |    5 |
| cftr    | missing_cat_rate__q25__score_first                 |      0.948207 |       0.745241 | 0.949721 | 0.74076  |      0.809524 | 0.944444 |    4 |    5 |
| cftr    | missing_cat_rate__q25__balanced                    |      0.948207 |       0.745241 | 0.949721 | 0.74076  |      0.809524 | 0.944444 |    4 |    5 |
| cftr    | missing_cat_rate__q25__specificity_guarded         |      0.948207 |       0.745241 | 0.949721 | 0.74076  |      0.809524 | 0.944444 |    4 |    5 |
| cftr    | missing_cat_rate__q50__score_first                 |      0.948207 |       0.745241 | 0.949721 | 0.74076  |      0.809524 | 0.944444 |    4 |    5 |
| kanser  | missing_ek_rate__q25__score_first                  |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | missing_ek_rate__q25__balanced                     |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | missing_ek_rate__q25__specificity_guarded          |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | missing_ek_rate__q50__score_first                  |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | missing_ek_rate__q50__balanced                     |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | missing_ek_rate__q50__specificity_guarded          |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | base_abs_margin__q25__score_first                  |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | base_abs_margin__q25__balanced                     |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | base_abs_margin__q25__specificity_guarded          |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| kanser  | base_abs_margin__q50__score_first                  |      0.953555 |       0.751511 | 0.928826 | 0.753917 |      0.725    | 0.973881 |   33 |    7 |
| master  | categorical_missing_rate__q25__specificity_guarded |      0.922148 |       0.575482 | 0.901377 | 0.588965 |      0.585678 | 0.94416  |  324 |  120 |
| master  | missing_cat_rate__q25__specificity_guarded         |      0.922148 |       0.575482 | 0.901377 | 0.588965 |      0.585678 | 0.94416  |  324 |  120 |
| master  | missing_total_rate__q75__score_first               |      0.921817 |       0.572431 | 0.900821 | 0.585716 |      0.580563 | 0.944625 |  328 |  119 |
| master  | missing_total_rate__q75__balanced                  |      0.921817 |       0.572431 | 0.900821 | 0.585716 |      0.580563 | 0.944625 |  328 |  119 |
| master  | missing_total_rate__q75__specificity_guarded       |      0.921817 |       0.572431 | 0.900821 | 0.585716 |      0.580563 | 0.944625 |  328 |  119 |
| master  | missing_ek_rate__q25__score_first                  |      0.921817 |       0.572431 | 0.900821 | 0.585716 |      0.580563 | 0.944625 |  328 |  119 |
| master  | missing_ek_rate__q25__balanced                     |      0.921817 |       0.572431 | 0.900821 | 0.585716 |      0.580563 | 0.944625 |  328 |  119 |
| master  | missing_ek_rate__q25__specificity_guarded          |      0.921817 |       0.572431 | 0.900821 | 0.585716 |      0.580563 | 0.944625 |  328 |  119 |
| master  | missing_aa_rate__q25__score_first                  |      0.921817 |       0.572431 | 0.900821 | 0.585716 |      0.580563 | 0.944625 |  328 |  119 |
| master  | missing_aa_rate__q25__balanced                     |      0.921817 |       0.572431 | 0.900821 | 0.585716 |      0.580563 | 0.944625 |  328 |  119 |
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
| macro_equal_panel |                   0 |                    0 |          0 |           0 |                   0 |          0 |          0 |
| pooled_all_rows   |                   0 |                    0 |          0 |           0 |                   0 |          0 |          0 |
| master            |                   0 |                    0 |          0 |           0 |                   0 |          0 |          0 |
| pah               |                   0 |                    0 |          0 |           0 |                   0 |          0 |          0 |
