# Registry Stacking Exploration - alperen_04.06.2026-23.28_registry_stack_hgb_wide_registry_stacking_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Included source files: `108`
- Meta configs per panel: `12`
- Models: `hgb`
- Include analysis sources: `True`
- Include profile features: `True`
- Primary simulated prior: `0.80`

## Decision

| Panel | Recommendation | Candidate | Method | F1@80 delta | MCC@80 delta | Specificity delta | FP delta | FN delta |
|---|---|---|---|---:|---:|---:|---:|---:|
| cftr | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| kanser | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| master | promote_registry_stacking_candidate | hgb__raw__none__l2_regularization-0.05_learning_rate-0.1_max_iter-120_max_leaf_nodes-15_random_state-42__overlay_0.43_0.57_0.75 | uncertainty_overlay | 0.000288 | 0.002048 | 0.002558 | -2 | 0 |
| pah | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |

## Selected Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.932727 | 0.677273 | 0.640308 | 0.965738 | 0.939899 | 0.672303 | 398 | 131 |
| Pooled | 0.910354 | 0.615048 | 0.595939 | 0.953497 | 0.928198 | 0.605063 | 398 | 131 |

## Delta vs Reference

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.000072 | 0.000512 | 0.000100 | 0.000519 | 0.000639 | -2 | 0 |
| Pooled | 0.000229 | 0.001597 | 0.000308 | 0.001617 | 0.002030 | -2 | 0 |

## Interpretation

This is an exploration run. Meta-stacking predictions are fold-safe: each validation fold is predicted by a meta-model trained on the other folds only. Candidate selection is still based on OOF results, so a promoted run must be treated as a model-registry milestone, not as final hidden-test proof.
