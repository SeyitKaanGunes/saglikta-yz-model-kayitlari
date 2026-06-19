# Preprocessing / Prediction-Level Sprint

This run does not retrain on raw CSVs. It reads existing OOF prediction files, aligns rows by `dataset`, `Variant_ID`, and `y_true`, then applies calibration, prior-shift transforms, threshold selection, blends, and guards. Thresholds/calibration/guards are fit only on the `dev` split from the frozen assignment; holdout is reserved for locked evaluation.
