# Preprocessing / FN Restore Specialist

Raw local train CSVs are read but not copied into the repository. Numeric values are median-imputed inside the specialist pipeline; categorical AA/CAT fields are encoded as stable category codes with optional frequency and missingness features. Specialists train only on rows the baseline router predicted negative. The final guard can only flip negative predictions to positive.
