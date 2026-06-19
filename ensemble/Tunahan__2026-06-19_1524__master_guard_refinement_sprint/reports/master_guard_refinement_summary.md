# MASTER Guard Refinement Sprint

Generated: 2026-06-19T15:24:11

## Baseline

- Baseline run: `/Users/ytuna/Desktop/SYZ/external/saglikta-yz-model-kayitlari/ensemble/Tunahan__2026-06-19_1510__untried_gap_f1_mcc_sprint`
- Baseline Full OOF Macro F1/MCC: `0.934307 / 0.687641`
- Baseline Frozen F1@80/MCC@80: `0.940787 / 0.685579`
- Baseline MASTER F1/MCC/Specificity: `0.902423 / 0.594009 / 0.590793`

## Selected

- Candidate: `master_disagreement_guard_m0.015__analysis_alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration`
- Acceptance: `new_master_guard_candidate_passed_acceptance`
- Full OOF Macro F1/MCC: `0.934357 / 0.687899`
- Full OOF Macro F1@80/MCC@80: `0.941457 / 0.684348`
- Frozen F1@80/MCC@80: `0.940787 / 0.685579`
- MASTER F1/MCC/Specificity: `0.902623 / 0.595042 / 0.592072`

## Search

- Evaluated candidates: `68`
- Tried MASTER threshold-only moves, source-disagreement positive-to-negative guards, consensus guards, and beta/temperature-like confidence gates.
- Frozen holdout was used only for final locked evaluation.
