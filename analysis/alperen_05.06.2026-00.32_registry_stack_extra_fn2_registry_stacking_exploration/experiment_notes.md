# Registry Stacking Exploration - alperen_05.06.2026-00.32_registry_stack_extra_fn2_registry_stacking_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Included source files: `113`
- Meta configs per panel: `8`
- Models: `extra`
- Include analysis sources: `True`
- Include profile features: `True`
- Primary simulated prior: `0.80`

## Decision

| Panel | Recommendation | Candidate | Method | F1@80 delta | MCC@80 delta | Specificity delta | FP delta | FN delta |
|---|---|---|---|---:|---:|---:|---:|---:|
| cftr | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| kanser | promote_registry_stacking_candidate | extra__raw__none__max_depth-2_min_samples_leaf-3_n_estimators-350_random_state-42__overlay_0.40_0.60_0.25 | uncertainty_overlay | 0.000980 | 0.005868 | 0.008333 | -1 | 0 |
| master | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| pah | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |

## Selected Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.933045 | 0.678313 | 0.641752 | 0.965738 | 0.940072 | 0.673258 | 399 | 131 |
| Pooled | 0.910200 | 0.614240 | 0.594924 | 0.953497 | 0.928083 | 0.604265 | 399 | 131 |

## Delta vs Reference

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.000245 | 0.001467 | 0.000418 | 0.001559 | 0.002083 | -1 | 0 |
| Pooled | 0.000115 | 0.000799 | 0.000154 | 0.000808 | 0.001015 | -1 | 0 |

## Interpretation

This is an exploration run. Meta-stacking predictions are fold-safe: each validation fold is predicted by a meta-model trained on the other folds only. Candidate selection is still based on OOF results, so a promoted run must be treated as a model-registry milestone, not as final hidden-test proof.
