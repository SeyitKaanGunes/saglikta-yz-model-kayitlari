# Registry Stacking Exploration - alperen_05.06.2026-01.28_registry_stack_global_smoke_registry_stacking_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Included source files: `116`
- Meta configs per panel: `2`
- Models: `logreg`
- Include analysis sources: `True`
- Include profile features: `True`
- Primary simulated prior: `0.80`

## Decision

| Panel | Recommendation | Candidate | Method | F1@80 delta | MCC@80 delta | Specificity delta | FP delta | FN delta |
|---|---|---|---|---:|---:|---:|---:|---:|
| cftr | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| kanser | promote_registry_stacking_candidate | logreg__raw__none__C-0.01_random_state-42__overlay_0.40_0.60_0.25 | uncertainty_overlay | 0.000980 | 0.005868 | 0.008333 | -1 | 0 |
| master | promote_registry_stacking_candidate | logreg__raw__none__C-0.03_random_state-42__overlay_0.35_0.65_1.00 | uncertainty_overlay | 0.000144 | 0.001024 | 0.001279 | -1 | 0 |
| pah | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |

## Selected Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.933095 | 0.678572 | 0.642071 | 0.965738 | 0.940108 | 0.673514 | 398 | 131 |
| Pooled | 0.910354 | 0.615048 | 0.595939 | 0.953497 | 0.928198 | 0.605063 | 398 | 131 |

## Delta vs Reference

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.000281 | 0.001723 | 0.000468 | 0.001819 | 0.002403 | -2 | 0 |
| Pooled | 0.000229 | 0.001597 | 0.000308 | 0.001617 | 0.002030 | -2 | 0 |

## Interpretation

This is an exploration run. Meta-stacking predictions are fold-safe: each validation fold is predicted by a meta-model trained on the other folds only. Candidate selection is still based on OOF results, so a promoted run must be treated as a model-registry milestone, not as final hidden-test proof.
