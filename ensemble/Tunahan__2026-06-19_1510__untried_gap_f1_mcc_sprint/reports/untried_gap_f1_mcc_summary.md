# Untried Gap F1-MCC Sprint

Generated: 2026-06-19T15:10:37

## Baseline

- Baseline run: `ensemble/Tunahan__2026-06-05_1418__friend_registry_long_night_f1_mcc_search`
- Full OOF Macro F1/MCC: `0.933475 / 0.684884`
- Full OOF Macro F1@80/MCC@80: `0.940706 / 0.681081`
- Frozen holdout Macro F1@80/MCC@80: `0.940654 / 0.685744`

## What This Sprint Tried

- Inventory of tried / partial / untried tactics from all repository artifacts.
- Source probability rescoring from existing OOF prediction files.
- Constrained probability and rank blends.
- Temperature calibration and beta-style logistic calibration.
- Prior-shift odds correction.
- Predicted-positive-rate controlled thresholds.
- Low-confidence positive-to-negative guards.

## Selected Candidate

- Candidate: `router__best_dev_panel_objective`
- Mode: `panel_router`
- Acceptance: `new_candidate_passed_acceptance`
- Full OOF Macro F1/MCC: `0.934307 / 0.687641`
- Full OOF Macro F1@80/MCC@80: `0.941421 / 0.684093`
- Frozen holdout Macro F1@80/MCC@80: `0.940787 / 0.685579`
- Full MASTER F1/MCC/Specificity: `0.902423 / 0.594009 / 0.590793`
- Full KANSER F1/MCC: `0.936937 / 0.784873`
- Full CFTR F1/MCC: `0.955056 / 0.774598`
- Full PAH F1/MCC: `0.942813 / 0.597082`

## Best Frozen-Holdout Diagnostic

- Candidate: `source__ensemble_Tunahan__2026-06-05_1432__panel_best_full_run_values_predictions__probability__6d06544731`
- Frozen holdout objective: `0.862647`
- Frozen holdout Macro F1@80/MCC@80: `0.952894 / 0.739838`

## Counts

- Source files scanned: `134`
- Source probability candidates: `502`
- Evaluated prediction-level candidates: `764`

## Safety Notes

- Raw training CSVs were not copied.
- `Variant_ID` and labels are used only for alignment/evaluation, not as model features.
- Frozen holdout is not used to fit thresholds, calibration, or guards.
- Panel-best/oracle style outputs remain diagnostic, not final model proof.
