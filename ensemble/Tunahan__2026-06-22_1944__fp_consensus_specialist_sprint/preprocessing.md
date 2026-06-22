# Preprocessing / FP Consensus Specialist

Raw local train CSVs are read but not copied into the repository. Numeric values are median-imputed inside the specialist pipeline; categorical AA/CAT fields are encoded as stable category codes with optional frequency and missingness features. Specialists train only on rows the baseline router predicted positive. The final guard can only flip positive predictions to negative.
