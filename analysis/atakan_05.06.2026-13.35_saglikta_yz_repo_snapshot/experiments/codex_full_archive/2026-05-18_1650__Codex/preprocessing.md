# Preprocessing And Validation Summary

## Data inputs

The experiments used the available labeled training CSV files only:

- MASTER
- KANSER
- PAH
- CFTR

No official hidden test data was available locally.

## Feature preprocessing

The main pipeline applied these steps:

- Read raw CSV files.
- Keep `Variant_ID` as row identity only.
- Keep `Label` only as training/validation target.
- Convert categorical features such as `CAT_*` and `AA_*` to strings and fill missing categorical values with `NA`.
- Convert numeric features to numeric values.
- Fill numeric missing values with schema-defined group rules.
- Add missing indicator flags where the recipe requires them.
- Add aggregate features for AL/EK/numeric/categorical families.
- Add pair features such as AA and CAT combinations in friend-inspired recipes.
- Add leakage-safe target encoding using train/OOF folds only.
- Select model features according to each candidate schema.

## Validation strategy

Scores were measured locally with multiple validation views:

- `balanced_like_train`: MASTER group-safe validation split.
- `official_like_master`: benign-heavy MASTER validation simulation.
- `panel_no_overlap`: KANSER/PAH/CFTR rows whose `Variant_ID` does not overlap MASTER.

## Score selection

The main local proxy was:

```text
leaderboard_proxy = 0.5 * balanced_master_f1 + 0.5 * panel_no_overlap_default_mean_f1
```

The balanced selection score was:

```text
balanced_decision_score =
0.35 * proxy
+ 0.25 * official_like_f1
+ 0.20 * official_like_mcc
+ 0.15 * worst_panel_f1
+ 0.05 * precision
```

## Leakage controls

- `Variant_ID` is not a model feature.
- `Label` is not a model feature.
- Panel no-overlap validation excludes MASTER-overlapping `Variant_ID` rows.
- Target encoding is learned without validation labels.
- Calibration and stacking are based on validation/OOF-style predictions, not hidden test labels.
