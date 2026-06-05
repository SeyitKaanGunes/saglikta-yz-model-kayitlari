# Preprocessing

No new preprocessing is introduced in this packaging step.

Each CatBoost member uses its own stored schema and the existing `predict_teknofest.py` preprocessing logic:

- missing values and missing flags according to each schema,
- aggregate/friend features according to each schema,
- optional target encoding mappings stored in each schema,
- rank-average routing for PAH,
- positive-to-benign-only ExtraTrees guard for MASTER.

`Variant_ID` and `Label` are not model features.
