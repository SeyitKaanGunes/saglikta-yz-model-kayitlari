# Aggressive untried F1-MCC sprint

Output: `ensemble/Tunahan__2026-06-05_1405__aggressive_untried_f1_mcc_sprint`

## Baseline

- Current packaged challenger: Macro F1/MCC `0.8374 / 0.7426`.
- Baseline path: `ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/`.

## Best local sprint candidate

- Candidate: `catboost_zero_flags`
- Score mode / guard: `raw` / `specificity_guard`
- Mean lockbox Macro F1/MCC: `0.6502 / 0.5722`
- Status: `diagnostic_below_baseline`

## Decision

No guardrail-passing replacement beat the packaged router. Keep the current master_guard_plus_pah_blend router as the deployable baseline; use this sprint diagnostically.

## Files

- `metrics/final_decision_table.csv`
- `metrics/aggressive_candidate_summary.csv`
- `metrics/cleanlab_label_quality.csv`
- `metrics/prior_shift_ablation.csv`
- `metrics/guard_ablation.csv`
- `metrics/leakage_schema_check.csv`
- `metrics/tabpfn_diagnostic.csv`
- `manifests/final_aggressive_f1_mcc_router.json`