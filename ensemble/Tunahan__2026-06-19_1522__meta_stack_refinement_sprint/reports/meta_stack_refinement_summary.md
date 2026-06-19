# Meta-Stack Refinement Sprint

Generated: 2026-06-19T15:23:19

## Baseline

- Full OOF Macro F1/MCC: `0.934307 / 0.687641`
- Frozen F1@80/MCC@80: `0.940787 / 0.685579`

## Selected

- Candidate: `baseline_untried_gap_router`
- Acceptance: `no_meta_stack_candidate_cleared_guards; kept baseline`
- Full OOF Macro F1/MCC: `0.934307 / 0.687641`
- Full OOF Macro F1@80/MCC@80: `0.941421 / 0.684093`
- Frozen F1@80/MCC@80: `0.940787 / 0.685579`
- MASTER F1/MCC: `0.902423 / 0.594009`

## Search

- Evaluated candidates: `1345`
- Meta-model: panel-specific LogisticRegression over existing OOF probabilities.
- Training: frozen dev split only.
- Evaluation: full OOF and frozen holdout.
