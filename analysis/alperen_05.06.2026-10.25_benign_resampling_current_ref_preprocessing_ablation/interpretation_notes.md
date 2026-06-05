# Benign Resampling Current-Reference Ablation - Interpretation

## Reference Label Caveat

This run was executed with:

`--reference-run ensemble\alperen_05.06.2026-00.58_registry_stack_fn0`

Generated tables still use the legacy label `baseline_21_35`. In this run, that label means the current `00.58_fn0` reference.

## Decision

Decision: `reject_benign_resampling_for_default`

Fold-local benign oversampling does not improve the current default.

## Key Evidence

- Current reference macro: `F1@80=0.940288`, `MCC@80=0.674792`, specificity `0.643670`, FP `393`, FN `131`.
- Benign oversampling macro: `F1@80=0.915143`, `MCC@80=0.500775`, specificity `0.454562`, FP `435`, FN `101`.
- PAH specificity improved from `0.370968` to `0.419355`, but FN increased from `0` to `13`; this violates the FN guardrail.
- MASTER FN decreased from `119` to `88`, but FP increased from `322` to `399` and `MCC@80` dropped from `0.578564` to `0.532588`.

## Interpretation

Benign oversampling changes the operating point toward more benign predictions, but the error trade-off is not stable enough for the PDR metric profile. No synthetic or resampling branch should become the default without stronger holdout evidence.
