# Targeted Current-Reference Preprocessing Ablation - Interpretation

## Reference Label Caveat

This run was executed with:

`--reference-run ensemble\alperen_05.06.2026-00.58_registry_stack_fn0`

Some generated tables still use the legacy label `baseline_21_35`. In this experiment, that label must be read as the current `00.58_fn0` reference, not the older `21.35` run.

## Decision

Decision: `keep_current_00_58_as_default`

The targeted preprocessing variants did not improve the current default under the PDR metric view.

## Key Evidence

- Current reference macro: `F1@80=0.940288`, `MCC@80=0.674792`, specificity `0.643670`, FP `393`, FN `131`.
- PAH rank-normalized numeric preprocessing raised specificity from `0.370968` to `0.451613`, but FN increased from `0` to `10` and `F1@80` dropped from `0.927103` to `0.919540`.
- PAH benign-detector overlay reduced FP from `39` to `35`, but FN increased from `0` to `14`; this is not acceptable as a default operating point.
- MASTER top-k feature selection reduced FN from `119` to `79`, but FP increased from `322` to `393`, specificity dropped from `0.588235` to `0.497442`, and `MCC@80` dropped.
- No missingness, rank-normalization, top-k selection, or benign-detector overlay candidate beat the current reference on the combined F1/MCC/specificity decision profile.

## Follow-Up

No broad preprocessing expansion is recommended from this branch. These variants can be mentioned in PDR as rejected ablations with measured trade-offs.
