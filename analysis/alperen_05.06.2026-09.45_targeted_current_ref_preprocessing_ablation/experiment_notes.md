# Preprocessing Ablation Suite - alperen_05.06.2026-09.45_targeted_current_ref_preprocessing_ablation

## Scope

- Reference run: `ensemble\alperen_05.06.2026-00.58_registry_stack_fn0`
- Screened variants: `missing_features, rank_numeric, topk_feature_selection, benign_detector_overlay`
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

| variant                 |   f1_prior_80 |   mcc_prior_80 |   specificity |   recall |   fp |   fn |   f1_prior_80_delta_vs_21_35 |   mcc_prior_80_delta_vs_21_35 |   specificity_delta_vs_21_35 |
|:------------------------|--------------:|---------------:|--------------:|---------:|-----:|-----:|-----------------------------:|------------------------------:|-----------------------------:|
| baseline_21_35          |      0.927103 |       0.566178 |      0.370968 | 1        |   39 |    0 |                     0        |                      0        |                     0        |
| benign_detector_overlay |      0.91112  |       0.474995 |      0.435484 | 0.954839 |   35 |   14 |                    -0.015983 |                     -0.091183 |                     0.064516 |
| missing_features        |      0.914199 |       0.476057 |      0.387097 | 0.970968 |   38 |    9 |                    -0.012904 |                     -0.090121 |                     0.016129 |
| rank_numeric            |      0.91954  |       0.523572 |      0.451613 | 0.967742 |   34 |   10 |                    -0.007563 |                     -0.042605 |                     0.080645 |
| topk_feature_selection  |      0.90595  |       0.437795 |      0.403226 | 0.951613 |   37 |   15 |                    -0.021153 |                     -0.128383 |                     0.032258 |

## Macro Comparison

| variant                 |   f1_prior_80 |   mcc_prior_80 |   specificity |   recall |   fp |   fn |   f1_prior_80_delta_vs_21_35 |   mcc_prior_80_delta_vs_21_35 |   specificity_delta_vs_21_35 |
|:------------------------|--------------:|---------------:|--------------:|---------:|-----:|-----:|-----------------------------:|------------------------------:|-----------------------------:|
| baseline_21_35          |      0.940288 |       0.674792 |      0.64367  | 0.965738 |  393 |  131 |                     0        |                      0        |                     0        |
| benign_detector_overlay |      0.914256 |       0.514551 |      0.508023 | 0.945544 |  363 |  151 |                    -0.026032 |                     -0.16024  |                    -0.135647 |
| missing_features        |      0.91756  |       0.517212 |      0.467845 | 0.960356 |  391 |  117 |                    -0.022728 |                     -0.15758  |                    -0.175825 |
| rank_numeric            |      0.917928 |       0.531424 |      0.501382 | 0.95409  |  385 |  138 |                    -0.02236  |                     -0.143368 |                    -0.142288 |
| topk_feature_selection  |      0.914102 |       0.49386  |      0.450334 | 0.957426 |  430 |   94 |                    -0.026186 |                     -0.180932 |                    -0.193336 |

## Interpretation

This is a screening run, not a default model replacement. A preprocessing candidate must beat the current operating point under the PAH FN guardrail before being promoted.
