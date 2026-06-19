# Preprocessing / Fold-Stability Router

No raw training CSV is copied or pushed. Existing OOF probabilities are aligned by `dataset`, `Variant_ID`, and `y_true`. Source selection uses nested dev-fold thresholding per panel. Frozen holdout is final evaluation only.
