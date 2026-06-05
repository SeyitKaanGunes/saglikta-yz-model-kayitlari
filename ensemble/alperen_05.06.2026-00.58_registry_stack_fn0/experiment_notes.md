# Registry Stacking FN-Zero Candidate

- Source exploration: `analysis\alperen_05.06.2026-00.58_registry_stack_logreg_fn0_registry_stacking_exploration`
- Reference run: `ensemble/alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Model family: fold-safe logistic registry stacking
- Source pool: `109` registry prediction files
- Meta configs per panel: `56`
- Guardrail: promoted panel candidates must satisfy `FN_delta <= 0`

## Decision

This milestone promotes registry-stacking corrections on KANSER and MASTER while keeping CFTR and PAH unchanged. It is the recall-safe/default registry-stacking candidate because it improves F1@80, MCC@80 and specificity without increasing false negatives.

## Delta vs 22.25

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | +0.000460 | +0.003001 | +0.000719 | +0.003114 | +0.004002 | -7 | 0 |
| Pooled | +0.000803 | +0.005582 | +0.001080 | +0.005650 | +0.007107 | -7 | 0 |

## Panel Deltas

| Panel | Candidate | F1@80 delta | MCC@80 delta | Specificity delta | FP delta | FN delta |
|---|---|---:|---:|---:|---:|---:|
| CFTR | reference_current | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| KANSER | `logreg__raw__none__C-0.01_random_state-42__overlay_0.40_0.60_0.25` | +0.000980 | +0.005868 | +0.008333 | -1 | 0 |
| MASTER | `logreg__rank_logit__balanced__C-3.0_random_state-42__overlay_0.43_0.57_0.50` | +0.000864 | +0.006134 | +0.007673 | -6 | 0 |
| PAH | reference_current | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |

## Current Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.933345 | 0.679868 | 0.643670 | 0.965738 | 0.940288 | 0.674792 | 393 | 131 |
| Pooled | 0.911126 | 0.619082 | 0.601015 | 0.953497 | 0.928771 | 0.609048 | 393 | 131 |

## Frozen Pseudo-Hidden Holdout Check

Follow-up audit: `analysis/alperen_05.06.2026-11.35_current_default_frozen_holdout_validation`

Protocol: fixed `20%` stratified pseudo-hidden holdout, split seed `20260605`. Panel thresholds were selected only on the non-holdout dev split and applied unchanged to the holdout.

Result: this run did not degrade the `22.25` reference on the frozen holdout. Holdout F1@80, MCC@80, specificity, FP and FN were identical to the reference (`FP=80`, `FN=35`). The evidence label is `no_holdout_degradation_only`: the holdout did not independently reproduce the small OOF lift, because this run changed `0` holdout predictions versus `22.25`.

Decision impact: keep this run as current default because full OOF and fold-audit evidence shows `7` fixed errors and no new errors, while the frozen holdout does not show degradation. Keep `22.25` as the simpler fallback if the team decides to require independent holdout lift rather than no-degradation.

## Alternatives

- `ensemble/alperen_05.06.2026-00.02_registry_stack_fn2` gives stronger MCC/specificity than this run, but increases FN by `+3`.
- `analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration` is the specificity-heavy alternative with FP `-20`, but FN `+9`.

Default recommendation: use this FN-zero candidate unless the final scoring policy clearly rewards specificity/MCC enough to accept additional false negatives.
