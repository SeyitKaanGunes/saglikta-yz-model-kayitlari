# Preprocessing / Nested Meta-Stack

No raw training CSV is copied or pushed. Existing OOF probability columns are aligned by `dataset`, `Variant_ID`, and `y_true`. The meta-model is trained in a nested/fold-out way inside the dev split to avoid in-sample meta-stack inflation. Frozen holdout is final evaluation only.
