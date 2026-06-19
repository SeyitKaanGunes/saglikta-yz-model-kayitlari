# Preprocessing / Meta-Stack Refinement

No raw training CSV is copied or pushed. Existing OOF probability columns are aligned by `dataset`, `Variant_ID`, and `y_true`. Panel-specific LogisticRegression meta-models are fit only on the frozen dev split. Frozen holdout is used only for final evaluation.
