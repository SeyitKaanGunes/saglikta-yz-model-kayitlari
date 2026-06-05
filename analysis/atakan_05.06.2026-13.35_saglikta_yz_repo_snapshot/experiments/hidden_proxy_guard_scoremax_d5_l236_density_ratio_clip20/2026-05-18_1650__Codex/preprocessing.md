# Preprocessing

This model uses the `score_max_stats` recipe:

- group-fill numeric preprocessing,
- categorical string fill,
- missing flags,
- AL/EK/numeric aggregate features,
- leakage-safe target encoding,
- top-300 feature subset,
- `density_ratio_clip20` training pool.

The density-ratio pool uses adversarial validation signals to reweight panel/domain-shifted rows, with sample weights clipped to a conservative range.
