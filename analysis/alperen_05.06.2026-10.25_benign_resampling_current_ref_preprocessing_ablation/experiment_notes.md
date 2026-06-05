# Preprocessing Ablation Suite - alperen_05.06.2026-10.25_benign_resampling_current_ref_preprocessing_ablation

## Scope

- Reference run: `ensemble\alperen_05.06.2026-00.58_registry_stack_fn0`
- Screened variants: `benign_oversample`
- Primary prior: `0.80` positive class
- CV: stratified `5` folds, seed `42`, CatBoost iterations `200`
- Decision rule: PAH default can change only if FN stays within `baseline + 1` and F1@80/MCC@80/specificity improve together.

## Decision

- Recommendation: `keep_21_35_as_default`
- Recall-safe default: `baseline_21_35`
- Specificity-heavy alternative: `baseline_21_35`
- PAH baseline FP/FN: `39/0`
- Selected FP/FN: `39/0`
- Alternative FP/FN: `39/0`

## PAH Comparison

| variant           |   f1_prior_80 |   mcc_prior_80 |   specificity |   recall |   fp |   fn |   f1_prior_80_delta_vs_21_35 |   mcc_prior_80_delta_vs_21_35 |   specificity_delta_vs_21_35 |
|:------------------|--------------:|---------------:|--------------:|---------:|-----:|-----:|-----------------------------:|------------------------------:|-----------------------------:|
| baseline_21_35    |      0.927103 |       0.566178 |      0.370968 | 1        |   39 |    0 |                      0       |                      0        |                     0        |
| benign_oversample |      0.911043 |       0.468961 |      0.419355 | 0.958065 |   36 |   13 |                     -0.01606 |                     -0.097217 |                     0.048387 |

## Macro Comparison

| variant           |   f1_prior_80 |   mcc_prior_80 |   specificity |   recall |   fp |   fn |   f1_prior_80_delta_vs_21_35 |   mcc_prior_80_delta_vs_21_35 |   specificity_delta_vs_21_35 |
|:------------------|--------------:|---------------:|--------------:|---------:|-----:|-----:|-----------------------------:|------------------------------:|-----------------------------:|
| baseline_21_35    |      0.940288 |       0.674792 |      0.64367  | 0.965738 |  393 |  131 |                     0        |                      0        |                     0        |
| benign_oversample |      0.915143 |       0.500775 |      0.454562 | 0.958558 |  435 |  101 |                    -0.025145 |                     -0.174017 |                    -0.189107 |

## Interpretation

This is a screening run, not a default model replacement. A preprocessing candidate must beat the current operating point under the PAH FN guardrail before being promoted.
