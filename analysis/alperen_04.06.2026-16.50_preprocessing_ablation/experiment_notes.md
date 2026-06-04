# Preprocessing Ablation Suite - alperen_04.06.2026-16.50_preprocessing_ablation

## Scope

- Reference run: `ensemble\alperen_03.06.2026-21.35`
- Screened variants: `missing_features, rank_numeric, topk_feature_selection, benign_detector_overlay`
- Primary prior: `0.80` positive class
- CV: stratified `5` folds, seed `42`, CatBoost iterations `300`
- Decision rule: PAH default can change only if FN stays within `baseline + 1` and F1@80/MCC@80/specificity improve together.

## Decision

- Recommendation: `keep_21_35_as_default`
- Recall-safe default: `baseline_21_35`
- Specificity-heavy alternative: `baseline_21_35`
- PAH baseline FP/FN: `39/1`
- Selected FP/FN: `39/1`
- Alternative FP/FN: `39/1`

## PAH Comparison

| variant                 |   f1_prior_80 |   mcc_prior_80 |   specificity |   recall |   fp |   fn |   f1_prior_80_delta_vs_21_35 |   mcc_prior_80_delta_vs_21_35 |   specificity_delta_vs_21_35 |
|:------------------------|--------------:|---------------:|--------------:|---------:|-----:|-----:|-----------------------------:|------------------------------:|-----------------------------:|
| baseline_21_35          |      0.925496 |       0.552512 |      0.370968 | 0.996774 |   39 |    1 |                     0        |                      0        |                     0        |
| benign_detector_overlay |      0.912629 |       0.471949 |      0.403226 | 0.964516 |   37 |   11 |                    -0.012867 |                     -0.080563 |                     0.032258 |
| missing_features        |      0.907692 |       0.452461 |      0.419355 | 0.951613 |   36 |   15 |                    -0.017804 |                     -0.10005  |                     0.048387 |
| rank_numeric            |      0.916124 |       0.500618 |      0.435484 | 0.964516 |   35 |   11 |                    -0.009372 |                     -0.051894 |                     0.064516 |
| topk_feature_selection  |      0.904375 |       0.443805 |      0.435484 | 0.941935 |   35 |   18 |                    -0.021121 |                     -0.108706 |                     0.064516 |

## Macro Comparison

| variant                 |   f1_prior_80 |   mcc_prior_80 |   specificity |   recall |   fp |   fn |   f1_prior_80_delta_vs_21_35 |   mcc_prior_80_delta_vs_21_35 |   specificity_delta_vs_21_35 |
|:------------------------|--------------:|---------------:|--------------:|---------:|-----:|-----:|-----------------------------:|------------------------------:|-----------------------------:|
| baseline_21_35          |      0.936695 |       0.649481 |      0.608969 | 0.966641 |  407 |  142 |                     0        |                      0        |                     0        |
| benign_detector_overlay |      0.926963 |       0.583653 |      0.535519 | 0.964016 |  426 |  151 |                    -0.009732 |                     -0.065828 |                    -0.07345  |
| missing_features        |      0.923547 |       0.564364 |      0.539716 | 0.956396 |  430 |  140 |                    -0.013147 |                     -0.085117 |                    -0.069253 |
| rank_numeric            |      0.926657 |       0.603084 |      0.619024 | 0.945249 |  422 |  154 |                    -0.010038 |                     -0.046396 |                     0.010055 |
| topk_feature_selection  |      0.925124 |       0.576345 |      0.54797  | 0.957803 |  441 |  140 |                    -0.011571 |                     -0.073136 |                    -0.060999 |

## Interpretation

This is a screening run, not a default model replacement. A preprocessing candidate must beat the current operating point under the PAH FN guardrail before being promoted.
