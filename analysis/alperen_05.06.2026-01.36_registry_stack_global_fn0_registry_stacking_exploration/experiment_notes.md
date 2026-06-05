# Registry Stacking Exploration - alperen_05.06.2026-01.36_registry_stack_global_fn0_registry_stacking_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Included source files: `117`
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
| master | promote_registry_stacking_candidate | logreg__raw__balanced__C-0.01_random_state-42__overlay_0.43_0.57_0.75 | uncertainty_overlay | 0.000720 | 0.005113 | 0.006394 | -5 | 0 |
| pah | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |

## Selected Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.933295 | 0.679610 | 0.643350 | 0.965738 | 0.940252 | 0.674537 | 394 | 131 |
| Pooled | 0.910972 | 0.618276 | 0.600000 | 0.953497 | 0.928657 | 0.608252 | 394 | 131 |

## Delta vs Reference

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.000425 | 0.002745 | 0.000668 | 0.002856 | 0.003682 | -6 | 0 |
| Pooled | 0.000688 | 0.004785 | 0.000926 | 0.004845 | 0.006091 | -6 | 0 |

## Interpretation

This is an exploration run. Meta-stacking predictions are fold-safe: each validation fold is predicted by a meta-model trained on the other folds only. Candidate selection is still based on OOF results, so a promoted run must be treated as a model-registry milestone, not as final hidden-test proof.
