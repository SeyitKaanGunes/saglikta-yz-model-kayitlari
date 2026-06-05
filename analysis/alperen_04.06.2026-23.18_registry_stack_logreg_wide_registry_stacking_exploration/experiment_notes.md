# Registry Stacking Exploration - alperen_04.06.2026-23.18_registry_stack_logreg_wide_registry_stacking_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Included source files: `107`
- Meta configs per panel: `8`
- Models: `logreg`
- Include analysis sources: `True`
- Include profile features: `True`
- Primary simulated prior: `0.80`

## Decision

| Panel | Recommendation | Candidate | Method | F1@80 delta | MCC@80 delta | Specificity delta | FP delta | FN delta |
|---|---|---|---|---:|---:|---:|---:|---:|
| cftr | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| kanser | promote_registry_stacking_candidate | logreg__raw__none__C-0.01_random_state-42__overlay_0.40_0.60_0.25 | uncertainty_overlay | 0.000980 | 0.005868 | 0.008333 | -1 | 0 |
| master | promote_registry_stacking_candidate | logreg__raw__none__C-3.0_random_state-42__overlay_0.40_0.60_0.75 | uncertainty_overlay | 0.000432 | 0.003070 | 0.003836 | -3 | 0 |
| pah | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |

## Selected Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.933195 | 0.679091 | 0.642711 | 0.965738 | 0.940180 | 0.674026 | 396 | 131 |
| Pooled | 0.910663 | 0.616663 | 0.597970 | 0.953497 | 0.928427 | 0.606659 | 396 | 131 |

## Delta vs Reference

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.000353 | 0.002235 | 0.000568 | 0.002338 | 0.003042 | -4 | 0 |
| Pooled | 0.000459 | 0.003192 | 0.000617 | 0.003232 | 0.004061 | -4 | 0 |

## Interpretation

This is an exploration run. Meta-stacking predictions are fold-safe: each validation fold is predicted by a meta-model trained on the other folds only. Candidate selection is still based on OOF results, so a promoted run must be treated as a model-registry milestone, not as final hidden-test proof.
