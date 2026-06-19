# Preprocessing / FP Specialist

Raw train CSVs are read from the local SYZ workspace but are not copied or pushed. Features are numeric/categorical code representations plus optional missingness and group aggregates. Specialists train only on rows the baseline router predicted positive. Dev specialist probabilities are fold-out; holdout is scored by a specialist fit on all dev positives.
