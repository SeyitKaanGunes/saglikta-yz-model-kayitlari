# Preprocessing

This model uses a panel-aware feature recipe:

- `panel_feature_plus_te`,
- panel-weighted all-labeled training pool modified through precision-guarded selection,
- categorical pair features,
- AL/EK/numeric aggregate features,
- leakage-safe target encoding,
- top-300 feature subset.

It was selected as the best robust single model by balanced decision score.
