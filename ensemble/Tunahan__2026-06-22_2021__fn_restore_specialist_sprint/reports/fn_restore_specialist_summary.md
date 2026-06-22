# FN Restore Specialist Sprint

Generated: 2026-06-22T20:37:42

## Baseline

- Candidate: `baseline_current_fp_consensus`
- Full OOF Macro F1/MCC: `0.935205 / 0.691026`
- Frozen F1@80/MCC@80: `0.942042 / 0.692571`

## Selected

- Candidate: `baseline_current_fp_consensus`
- Acceptance: `no_fn_restore_candidate_cleared_guards; kept baseline`
- Full OOF Macro F1/MCC: `0.935205 / 0.691026`
- Frozen F1@80/MCC@80: `0.942042 / 0.692571`
- MASTER F1/MCC: `0.902623 / 0.595042`
- KANSER F1/MCC: `0.940325 / 0.797383`

## Protocol

- Evaluated candidates: `193`
- Baseline router is never retrained.
- Specialists train only on baseline-negative rows and can only flip negative to positive.
- Dev specialist predictions are fold-out; frozen holdout is scored by dev-fit specialists.
- Thresholds are learned on dev only; holdout is locked final evaluation.
- Raw training CSVs are read locally and are not pushed.
