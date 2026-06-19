# False-Positive Specialist Refinement Sprint

Generated: 2026-06-19T15:42:33

## Baseline

- Full OOF Macro F1/MCC: `0.934357 / 0.687899`
- Frozen F1@80/MCC@80: `0.940787 / 0.685579`
- MASTER F1/MCC: `0.902623 / 0.595042`

## Selected

- Candidate: `fp_specialist__et_with_missing_master_kanser_d3_l8`
- Acceptance: `new_fp_specialist_candidate_passed_acceptance`
- Full OOF Macro F1/MCC: `0.934780 / 0.689463`
- Full OOF Macro F1@80/MCC@80: `0.941704 / 0.685811`
- Frozen F1@80/MCC@80: `0.942042 / 0.692571`
- MASTER F1/MCC: `0.902623 / 0.595042`

## Search

- Evaluated candidates: `91`
- Models train only on router-positive rows.
- Dev specialist predictions are fold-out.
- Holdout is final locked evaluation.
- Raw CSVs are read locally but not pushed.
