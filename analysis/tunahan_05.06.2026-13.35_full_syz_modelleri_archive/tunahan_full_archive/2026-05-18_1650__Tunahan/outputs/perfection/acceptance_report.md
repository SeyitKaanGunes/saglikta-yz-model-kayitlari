# Perfection Acceptance Report

- Full run: 10 CatBoost candidates, 10 seeds, Logistic Regression and ExtraTrees baselines.
- Best robust selection objective: `top5_probability_average` with `0.6542`.
- Best robust single CatBoost: `group_fill_depth5_agg`.
- Best legacy-objective seed checkpoint: `fast_depth5_nan_flags`, seed `404`, objective `0.8637`.
- Previous legacy objective reference: `0.8629`.
- Best legacy checkpoint MASTER balanced F1: `0.9036`.
- Best legacy checkpoint panel no-overlap default mean F1: `0.8238`.
- Official-like MASTER metrics for `top5_probability_average`: F1 `0.5263`, MCC `0.4449`, precision `0.4328`, recall `0.6831`.
- Final threshold policy does not use panel no-overlap oracle labels; oracle rows are diagnostic only.
- Leakage check: `Variant_ID` and `Label` are absent from all exported model feature lists.
- Panel no-overlap exported rows: `293`, with `0` MASTER overlap rows.
