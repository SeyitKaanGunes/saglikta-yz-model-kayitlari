# Registry Stacking FN-Guarded Candidate

- Source exploration: `analysis\alperen_05.06.2026-00.02_registry_stack_logreg_fn2_registry_stacking_exploration`
- Reference run: `ensemble/alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Model family: fold-safe logistic registry stacking
- Source pool: `109` registry prediction files
- Meta configs per panel: `56`
- Guardrail: promoted panel candidates must satisfy `FN_delta <= 2`

## Decision

This milestone promotes registry-stacking corrections on KANSER, MASTER and PAH. CFTR remains unchanged from the reference. The selected candidates are fold-safe OOF meta corrections: each validation fold is predicted by a meta-model trained only on the other folds.

## Delta vs 22.25

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | +0.000938 | +0.006839 | +0.001301 | +0.006657 | +0.019946 | -11 | +3 |
| Pooled | +0.000707 | +0.006263 | +0.001145 | +0.006709 | +0.011168 | -11 | +3 |

## Panel Deltas

| Panel | Candidate | F1@80 delta | MCC@80 delta | Specificity delta | FP delta | FN delta |
|---|---|---:|---:|---:|---:|---:|
| CFTR | reference_current | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| KANSER | `logreg__rank_logit__none__C-1.0_random_state-42__overlay_0.40_0.60_1.00` | +0.001029 | +0.008480 | +0.025000 | -3 | +1 |
| MASTER | `logreg__logit__none__C-1.0_random_state-42__overlay_0.35_0.65_1.00` | +0.000720 | +0.005113 | +0.006394 | -5 | 0 |
| PAH | `logreg__logit__balanced__C-3.0_random_state-42__rank_blend_0.50` | +0.002007 | +0.013762 | +0.048387 | -3 | +2 |

## Current Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.933928 | 0.683410 | 0.659614 | 0.963192 | 0.940766 | 0.678630 | 389 | 134 |
| Pooled | 0.911190 | 0.620141 | 0.605076 | 0.952432 | 0.928675 | 0.609729 | 389 | 134 |

## Alternative

`analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration` is the stronger MCC/specificity-heavy alternative. It gives pooled MCC@80 `+0.008471` and FP `-20`, but increases FN by `+9`. The FN-guarded `00.02` run is the better default because it keeps the false-negative increase smaller while improving F1@80, MCC@80 and specificity together.
