# Nested Meta-Stack Refinement Sprint

Generated: 2026-06-19T15:31:15

## Baseline

- Full OOF Macro F1/MCC: `0.934357 / 0.687899`
- Frozen F1@80/MCC@80: `0.940787 / 0.685579`

## Selected

- Candidate: `baseline_current_router`
- Acceptance: `no_nested_meta_stack_candidate_cleared_guards; kept baseline`
- Full OOF Macro F1/MCC: `0.934357 / 0.687899`
- Full OOF Macro F1@80/MCC@80: `0.941457 / 0.684348`
- Frozen F1@80/MCC@80: `0.940787 / 0.685579`
- MASTER F1/MCC: `0.902623 / 0.595042`

## Search

- Evaluated candidates: `2161`
- Method: panel-specific nested OOF LogisticRegression meta-stack.
- Dev predictions are fold-out predictions, not in-sample meta predictions.
- Holdout is final locked evaluation.
