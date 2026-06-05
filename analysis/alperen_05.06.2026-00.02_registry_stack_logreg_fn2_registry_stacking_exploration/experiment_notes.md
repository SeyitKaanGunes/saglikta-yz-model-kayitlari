# Registry Stacking Exploration - alperen_05.06.2026-00.02_registry_stack_logreg_fn2_registry_stacking_exploration

## Scope

- Reference run: `ensemble\alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Included source files: `110`
- Meta configs per panel: `56`
- Models: `logreg`
- Include analysis sources: `True`
- Include profile features: `True`
- Primary simulated prior: `0.80`

## Decision

| Panel | Recommendation | Candidate | Method | F1@80 delta | MCC@80 delta | Specificity delta | FP delta | FN delta |
|---|---|---|---|---:|---:|---:|---:|---:|
| cftr | keep_reference | reference_current | reference | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| kanser | promote_registry_stacking_candidate | logreg__rank_logit__none__C-1.0_random_state-42__overlay_0.40_0.60_1.00 | uncertainty_overlay | 0.001029 | 0.008480 | 0.025000 | -3 | 1 |
| master | promote_registry_stacking_candidate | logreg__logit__none__C-1.0_random_state-42__overlay_0.35_0.65_1.00 | uncertainty_overlay | 0.000720 | 0.005113 | 0.006394 | -5 | 0 |
| pah | promote_registry_stacking_candidate | logreg__logit__balanced__C-3.0_random_state-42__rank_blend_0.50 | rank_blend | 0.002007 | 0.013762 | 0.048387 | -3 | 2 |

## Selected Summary

| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.933928 | 0.683410 | 0.659614 | 0.963192 | 0.940766 | 0.678630 | 389 | 134 |
| Pooled | 0.911190 | 0.620141 | 0.605076 | 0.952432 | 0.928675 | 0.609729 | 389 | 134 |

## Delta vs Reference

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.000939 | 0.006839 | 0.001301 | 0.006657 | 0.019945 | -11 | 3 |
| Pooled | 0.000706 | 0.006263 | 0.001145 | 0.006710 | 0.011168 | -11 | 3 |

## Interpretation

This is an exploration run. Meta-stacking predictions are fold-safe: each validation fold is predicted by a meta-model trained on the other folds only. Candidate selection is still based on OOF results, so a promoted run must be treated as a model-registry milestone, not as final hidden-test proof.
