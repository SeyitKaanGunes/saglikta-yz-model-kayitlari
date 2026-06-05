# Registry Stacking Exploration - alperen_05.06.2026-00.58_registry_stack_logreg_fn0_registry_stacking_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Included source files: `114`
- Meta configs per panel: `56`
- Models: `logreg`
- Include analysis sources: `True`
- Include profile features: `True`
- Primary simulated prior: `0.80`

## Decision

| Panel | Recommendation | Candidate | Method | F1@80 delta | MCC@80 delta | Specificity delta | FP delta | FN delta |
|---|---|---|---|---:|---:|---:|---:|---:|
| cftr | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| kanser | promote_registry_stacking_candidate | logreg__raw__none__C-0.01_random_state-42__overlay_0.40_0.60_0.25 | uncertainty_overlay | 0.000980 | 0.005868 | 0.008333 | -1 | 0 |
| master | promote_registry_stacking_candidate | logreg__rank_logit__balanced__C-3.0_random_state-42__overlay_0.43_0.57_0.50 | uncertainty_overlay | 0.000864 | 0.006134 | 0.007673 | -6 | 0 |
| pah | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |

## Selected Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.933345 | 0.679868 | 0.643670 | 0.965738 | 0.940288 | 0.674792 | 393 | 131 |
| Pooled | 0.911126 | 0.619082 | 0.601015 | 0.953497 | 0.928771 | 0.609048 | 393 | 131 |

## Delta vs Reference

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.000461 | 0.003000 | 0.000719 | 0.003115 | 0.004001 | -7 | 0 |
| Pooled | 0.000803 | 0.005581 | 0.001080 | 0.005651 | 0.007107 | -7 | 0 |

## Interpretation

This is an exploration run. Meta-stacking predictions are fold-safe: each validation fold is predicted by a meta-model trained on the other folds only. Candidate selection is still based on OOF results, so a promoted run must be treated as a model-registry milestone, not as final hidden-test proof.
