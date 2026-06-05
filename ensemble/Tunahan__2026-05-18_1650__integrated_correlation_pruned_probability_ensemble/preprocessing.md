# Preprocessing

This candidate uses the same preprocessing as the integrated tactical night run:

- group-fill numeric preprocessing,
- categorical string fill,
- missing flags,
- AL/EK/numeric aggregate features,
- friend-inspired pair features where used by ensemble members,
- leakage-safe target encoding for CatBoost members that require it,
- global threshold policy from official-like MASTER validation.

Panel-specific thresholds were not promoted; the manifest uses the global threshold policy.
