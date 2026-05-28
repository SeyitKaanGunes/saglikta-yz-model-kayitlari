# Error and missingness analysis

## Compared runs

- Run A: `ensemble/seyitkaangunes_28.05.2026-17.10` as `f1_safe_17_10`
- Run B: `ensemble/seyitkaangunes_28.05.2026-17.51` as `mcc_improved_17_51`
- Decision column: `blend_y_pred_best_mcc`

## Pooled decision delta

- Run A confusion: TN=530, FP=455, FN=121, TP=2696
- Run B confusion: TN=555, FP=430, FN=143, TP=2674
- Delta B-A: FP=-25, FN=22, MCC=0.004354, F1=-0.000259

## Transition counts

- both_correct: 3196
- both_wrong_same: 543
- fp_fixed_by_b: 29
- fn_added_by_b: 26
- fn_fixed_by_b: 4
- fp_added_by_b: 4

## Missingness-only signal

- Best pooled missingness-only model: `missing_hist_gradient_boosting` with best-MCC=0.473911, best-F1=0.888062, ROC-AUC=0.810472.
- If missingness-only scores are materially above random, NaN pattern is itself label signal and should be preserved/engineered instead of blindly imputed away.

## Files

- `row_error_missingness.csv`: row-level statuses, transitions, probabilities, and missingness features.
- `comparison_missingness_summary.csv`: transition groups by dataset.
- `status_missingness_summary.csv`: TP/TN/FP/FN groups by dataset and run.
- `top_missing_patterns.csv`: most common full missingness masks.
- `missingness_only_summary.csv`: OOF metrics using only missingness features.
- `missingness_error_column_deltas.csv`: columns where missingness differs most between FP/TN or FN/TP.

## Top column-level leads

- kanser run=a `AL_286`: fp_minus_tn=0.404, fn_minus_tp=-0.698
- kanser run=a `AL_287`: fp_minus_tn=0.404, fn_minus_tp=-0.698
- kanser run=a `AL_288`: fp_minus_tn=0.404, fn_minus_tp=-0.698
- kanser run=a `AL_289`: fp_minus_tn=0.404, fn_minus_tp=-0.698
- kanser run=a `AL_187`: fp_minus_tn=0.397, fn_minus_tp=-0.682
- kanser run=a `AL_188`: fp_minus_tn=0.397, fn_minus_tp=-0.682
- kanser run=a `AL_189`: fp_minus_tn=0.397, fn_minus_tp=-0.682
- kanser run=a `AL_190`: fp_minus_tn=0.397, fn_minus_tp=-0.682
- kanser run=a `AL_191`: fp_minus_tn=0.397, fn_minus_tp=-0.682
- kanser run=a `AL_192`: fp_minus_tn=0.397, fn_minus_tp=-0.682
- kanser run=a `AL_193`: fp_minus_tn=0.397, fn_minus_tp=-0.682
- kanser run=a `AL_194`: fp_minus_tn=0.397, fn_minus_tp=-0.682
- kanser run=a `AL_195`: fp_minus_tn=0.397, fn_minus_tp=-0.682
- kanser run=a `AL_196`: fp_minus_tn=0.397, fn_minus_tp=-0.682
- kanser run=a `AL_197`: fp_minus_tn=0.397, fn_minus_tp=-0.682

## Actionable reading

B mainly trades some additional FN for fewer FP. The next useful experiments should target this boundary explicitly: use row/prefix missingness as meta-features, train a small error-correction/meta-classifier on blended probabilities plus missingness, and search dataset-specific thresholds under a minimum F1 constraint.
