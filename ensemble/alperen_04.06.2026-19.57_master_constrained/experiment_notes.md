# MASTER constrained experiment - alperen_04.06.2026-19.57_master_constrained

## Scope

- Reference run: `ensemble\seyitkaangunes_03.06.2026-22.00`
- Locked panels: `cftr, kanser, pah`
- Target panel: `master`
- Primary simulated positive prior: `0.80`
- Tried methods: threshold frontier, single source, constrained source blend, rank blend, uncertain-band overlay, source ablation, preprocessing-ablation OOF sources.

## Decision

- Recommendation: `promote_master_candidate`
- Selected candidate: `uncertain_0.30_0.70_0.75__alperen_21_35`
- Specificity-heavy alternative: `uncertain_0.35_0.65_1.00__ablation_missing_features`
- Score-first alternative: `pair_ref_0.40__ablation_missing_features`
- Reference MASTER F1@80/MCC@80/spec/FP/FN: `0.920351/0.554198/0.543478/357/108`
- Selected MASTER F1@80/MCC@80/spec/FP/FN: `0.919976/0.562104/0.572890/334/123`

## Selected MASTER Row

- F1: `0.898647`; MCC: `0.575846`; recall: `0.942764`; specificity: `0.572890`; F1@80: `0.919976`; MCC@80: `0.562104`.
- Delta vs reference on MASTER: F1@80 `-0.000375`, MCC@80 `0.007906`, specificity `0.029412`, FP `-23`, FN `15`.

## Top Guarded Candidates

| candidate                                            | method                 | source                           |   f1_prior_80 |   mcc_prior_80 |   specificity |   recall |   fp |   fn |   threshold |
|:-----------------------------------------------------|:-----------------------|:---------------------------------|--------------:|---------------:|--------------:|---------:|-----:|-----:|------------:|
| uncertain_0.30_0.70_0.75__alperen_21_35              | uncertain_band_overlay | alperen_21_35                    |      0.919976 |       0.562104 |      0.57289  | 0.942764 |  334 |  123 |    0.408907 |
| uncertain_0.30_0.70_0.75__alperen_20_40              | uncertain_band_overlay | alperen_20_40                    |      0.919976 |       0.562104 |      0.57289  | 0.942764 |  334 |  123 |    0.408907 |
| uncertain_0.30_0.70_0.75__alperen_22_45              | uncertain_band_overlay | alperen_22_45                    |      0.919976 |       0.562104 |      0.57289  | 0.942764 |  334 |  123 |    0.408907 |
| rank_pair_ref_0.50__ablation_missing_features        | rank_pair_blend        | ablation_missing_features        |      0.921809 |       0.560827 |      0.543478 | 0.952536 |  357 |  102 |    0.186626 |
| single__ablation_missing_features                    | single_source          | ablation_missing_features        |      0.921466 |       0.559645 |      0.544757 | 0.951605 |  356 |  104 |    0.337871 |
| uncertain_0.35_0.65_1.00__ablation_missing_features  | uncertain_band_overlay | ablation_missing_features        |      0.919035 |       0.559031 |      0.575448 | 0.940437 |  332 |  128 |    0.347153 |
| rank_pair_ref_0.65__ablation_missing_features        | rank_pair_blend        | ablation_missing_features        |      0.922281 |       0.558521 |      0.528133 | 0.956724 |  369 |   93 |    0.176544 |
| single__alperen_21_35                                | single_source          | alperen_21_35                    |      0.920921 |       0.558367 |      0.548593 | 0.949744 |  353 |  108 |    0.376212 |
| single__alperen_20_40                                | single_source          | alperen_20_40                    |      0.920921 |       0.558367 |      0.548593 | 0.949744 |  353 |  108 |    0.376212 |
| single__alperen_22_45                                | single_source          | alperen_22_45                    |      0.920921 |       0.558367 |      0.548593 | 0.949744 |  353 |  108 |    0.376212 |
| rank_pair_ref_0.30__ablation_benign_detector_overlay | rank_pair_blend        | ablation_benign_detector_overlay |      0.92072  |       0.55827  |      0.551151 | 0.948813 |  351 |  110 |    0.193074 |
| uncertain_0.35_0.65_0.75__alperen_21_35              | uncertain_band_overlay | alperen_21_35                    |      0.918892 |       0.557999 |      0.574169 | 0.940437 |  333 |  128 |    0.408907 |

## Interpretation

Default promotion is allowed only when the candidate improves MCC@80 and specificity while preserving F1@80 within the configured tolerance and keeping FN increase bounded.
