# Second-Order KANSER Overlay Candidate

- Source exploration: `analysis\alperen_04.06.2026-22.25_second_order_overlay_error_region_exploration`
- Reference run: `ensemble/alperen_04.06.2026-21.45_fine_overlay_mcc`
- Changed panel: KANSER
- Locked panels: CFTR, MASTER, PAH

## Decision

This milestone applies a second-order fold-safe uncertainty overlay only on KANSER. MASTER exploration did not beat the reference, so MASTER remains unchanged from `21.45`.

Selected KANSER candidate:

- `overlay_0.43_0.57_0.90__hgb_error_top80`

## Delta vs 21.45

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | +0.000732 | +0.004430 | +0.001246 | +0.004688 | +0.006250 | -3 | 0 |
| Pooled | +0.000344 | +0.002399 | +0.000462 | +0.002428 | +0.003046 | -3 | 0 |
| KANSER | +0.002927 | +0.017720 | +0.004985 | +0.018751 | +0.025000 | -3 | 0 |

## Current Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.932627 | 0.676753 | 0.639668 | 0.965738 | 0.939827 | 0.671791 | 400 | 131 |
| Pooled | 0.910046 | 0.613431 | 0.593909 | 0.953497 | 0.927968 | 0.603466 | 400 | 131 |
| KANSER | 0.933810 | 0.772667 | 0.750000 | 0.973881 | 0.956482 | 0.769231 | 30 | 7 |

## Interpretation

The gain is small but clean: KANSER false positives decrease without increasing false negatives, and pooled/macro F1@80 and MCC@80 both improve. This is the current strongest balanced registry candidate until a later exploration beats it under the same metrics.
