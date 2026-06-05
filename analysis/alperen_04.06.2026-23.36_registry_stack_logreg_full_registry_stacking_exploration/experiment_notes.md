# Registry Stacking Exploration - alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Included source files: `109`
- Meta configs per panel: `56`
- Models: `logreg`
- Include analysis sources: `True`
- Include profile features: `True`
- Primary simulated prior: `0.80`

## Decision

| Panel | Recommendation | Candidate | Method | F1@80 delta | MCC@80 delta | Specificity delta | FP delta | FN delta |
|---|---|---|---|---:|---:|---:|---:|---:|
| cftr | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| kanser | promote_registry_stacking_candidate | logreg__rank_logit__balanced__C-0.3_random_state-42__overlay_0.40_0.60_1.00 | uncertainty_overlay | 0.001029 | 0.008480 | 0.025000 | -3 | 1 |
| master | promote_registry_stacking_candidate | logreg__rank_logit__balanced__C-1.0_random_state-42__overlay_0.45_0.55_0.75 | uncertainty_overlay | 0.000950 | 0.008133 | 0.012788 | -10 | 2 |
| pah | promote_registry_stacking_candidate | logreg__logit__none__C-10.0_random_state-42__rank_blend_0.15 | rank_blend | 0.002561 | 0.022406 | 0.112903 | -7 | 6 |

## Selected Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.933876 | 0.684823 | 0.677341 | 0.959733 | 0.940962 | 0.681546 | 380 | 140 |
| Pooled | 0.911474 | 0.623105 | 0.614213 | 0.950302 | 0.928597 | 0.611938 | 380 | 140 |

## Delta vs Reference

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.001135 | 0.009755 | 0.001250 | 0.008069 | 0.037673 | -20 | 9 |
| Pooled | 0.000628 | 0.008471 | 0.001429 | 0.009673 | 0.020305 | -20 | 9 |

## Interpretation

This is an exploration run. Meta-stacking predictions are fold-safe: each validation fold is predicted by a meta-model trained on the other folds only. Candidate selection is still based on OOF results, so a promoted run must be treated as a model-registry milestone, not as final hidden-test proof.
