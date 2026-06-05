# Preprocessing

This probe does not introduce a new raw preprocessing pipeline.

Each blend member keeps its own existing CatBoost schema and preprocessing:

- `hidden_random_31_panel_feature_plus_te_official_hardened_all_labeled_d4__seed42__screen`
- `random_10_zero_plus_missing_flags_master_only_d5__seed19__final`

At prediction time, `predict_teknofest.py` loads each member schema, derives the required feature columns, applies each model separately, and then combines probabilities by rank average.

No `Variant_ID` or `Label` column is used as a model feature. `Variant_ID` is only an identifier and `Label` is only used for local validation metrics.
