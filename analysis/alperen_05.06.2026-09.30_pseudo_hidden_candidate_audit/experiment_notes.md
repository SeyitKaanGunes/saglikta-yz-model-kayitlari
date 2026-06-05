# Pseudo-Hidden Fold Audit

## Purpose

This audit compares promoted ensemble candidates against the reference run across existing OOF folds.
It is a stress test for fragility and fold concentration. It is not a hidden-test result.

## Reference

- `ensemble\alperen_04.06.2026-22.25_second_order_kanser_overlay`

## Candidates

- `ensemble\alperen_05.06.2026-00.58_registry_stack_fn0`
- `ensemble\alperen_05.06.2026-00.02_registry_stack_fn2`
- `analysis\alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration`

## Risk Summary

| candidate_run                                                                              | risk_label          |   pooled_f1_prior_80_delta |   pooled_mcc_prior_80_delta |   pooled_specificity_delta |   pooled_fp_delta |   pooled_fn_delta |   changed_prediction_count |   fixed_error_count |   new_error_count |
|:-------------------------------------------------------------------------------------------|:--------------------|---------------------------:|----------------------------:|---------------------------:|------------------:|------------------:|---------------------------:|--------------------:|------------------:|
| analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration | tradeoff_or_fragile |                0.000628059 |                  0.00847146 |                  0.0203046 |               -20 |                 9 |                         29 |                  20 |                 9 |
| ensemble/alperen_05.06.2026-00.02_registry_stack_fn2                                       | tradeoff_or_fragile |                0.000706478 |                  0.00626278 |                  0.0111675 |               -11 |                 3 |                         16 |                  12 |                 4 |
| ensemble/alperen_05.06.2026-00.58_registry_stack_fn0                                       | low_fragility       |                0.000802961 |                  0.00558126 |                  0.0071066 |                -7 |                 0 |                          7 |                   7 |                 0 |

## Interpretation Rule

- `low_fragility`: no pooled FN increase and no new OOF errors versus reference.
- `tradeoff_or_fragile`: candidate improves some metrics but introduces new errors or FN increase.

This artifact should be used as a model-registry decision aid, not as final hidden-test evidence.
