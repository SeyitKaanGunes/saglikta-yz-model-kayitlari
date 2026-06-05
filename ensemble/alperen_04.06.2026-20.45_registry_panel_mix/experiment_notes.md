# Registry Panel Mix Diagnostic

## Purpose

This run scanned existing registry prediction outputs panel by panel and re-scored them under the shared prior-aware metric view. It was used as a diagnostic step before the later error-region and registry-stacking milestones.

## Inputs

- Source file: `registry_candidate_scores.csv`
- Scope: `CFTR`, `KANSER`, `MASTER`, `PAH`
- Strategies compared:
  - `best_f1_prior`
  - `best_mcc_prior`
  - `balanced_guarded`
- Primary prior view: `80%` pathogenic / `20%` benign

## Result Summary

This run did not become a promoted model. It identified useful panel-level candidates, but the selected combinations were later superseded by:

- `ensemble/alperen_04.06.2026-20.41_error_region_conditional_combo`
- `ensemble/alperen_04.06.2026-21.45_fine_overlay_mcc`
- `ensemble/alperen_04.06.2026-22.25_second_order_kanser_overlay`
- `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0`

The run remains useful as an audit artifact because it records which registry sources were competitive before the more constrained overlay and stacking searches were introduced.

## Decision

Decision: `diagnostic_only_not_promoted`

Reason: later fold-safe overlay and registry-stacking milestones produced cleaner improvements with explicit FP/FN guardrails. This run should not be used as a default submission model.

## Notes

- Raw competition data is not included.
- The run contains only scoring and selection diagnostics.
- No hidden-test claim is made from this result.
