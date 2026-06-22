# FP Consensus Specialist Sprint

Generated: 2026-06-22T20:13:58

## Baseline

- Candidate: `baseline_current_fp_specialist`
- Full OOF Macro F1/MCC: `0.934780 / 0.689463`
- Frozen F1@80/MCC@80: `0.942042 / 0.692571`

## Selected

- Candidate: `fp_consensus__rf_consensus_with_missing_master_kanser_d4_l8_q70`
- Acceptance: `new_fp_consensus_candidate_passed_acceptance`
- Full OOF Macro F1/MCC: `0.935205 / 0.691026`
- Frozen F1@80/MCC@80: `0.942042 / 0.692571`
- MASTER F1/MCC: `0.902623 / 0.595042`
- KANSER F1/MCC: `0.940325 / 0.797383`

## Protocol

- Evaluated candidates: `193`
- Baseline router is never retrained.
- Specialists train only on baseline-positive rows and can only flip positive to negative.
- Dev specialist predictions are fold-out; frozen holdout is scored by dev-fit specialists.
- Thresholds are learned on dev only; holdout is locked final evaluation.
- Raw training CSVs are read locally and are not pushed.
