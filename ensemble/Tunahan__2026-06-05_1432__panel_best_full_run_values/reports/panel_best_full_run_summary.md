# Panel Best Full Run Values

Bu klasor, konusmada listelenen panel bazli en iyi modellerin full 3802 satirlik OOF/router kaydidir.

## Model Secimleri

| Panel | Kimden | Model | Threshold |
|---|---|---|---:|
| CFTR | Seyit | `ensemble/seyitkaangunes_28.05.2026-16.47` | 0.580 |
| KANSER | Tunahan + Alperen | `alperen_00.58 + alperen_00.02 rank-blend` | 0.260 |
| MASTER | Tunahan guard + Alperen | `alperen_00.58 + alperen_21.26 MASTER guard` | 0.335 |
| PAH | Seyit | `randomforest/seyitkaangunes_28.05.2026-00.45 seed52` | 0.640 |

## Holdout @80 Ozeti

| phase   | scope             |   f1_prior_80 |   mcc_prior_80 |   precision_prior_80 |   recall_prior_80 |   specificity_prior_80 |   tn |   fp |   fn |   tp |
|:--------|:------------------|--------------:|---------------:|---------------------:|------------------:|-----------------------:|-----:|-----:|-----:|-----:|
| holdout | cftr              |      1        |       1        |             1        |          1        |               1        |    4 |    0 |    0 |   18 |
| holdout | kanser            |      0.970252 |       0.845646 |             0.959276 |          0.981481 |               0.833333 |   20 |    4 |    1 |   53 |
| holdout | master            |      0.910768 |       0.529676 |             0.898614 |          0.923256 |               0.583333 |   91 |   65 |   33 |  397 |
| holdout | pah               |      0.951886 |       0.736437 |             0.921914 |          0.983871 |               0.666667 |    8 |    4 |    1 |   61 |
| holdout | pooled_all_rows   |      0.923602 |       0.5951   |             0.909692 |          0.937943 |               0.627551 |  123 |   73 |   35 |  529 |
| holdout | macro_equal_panel |      0.958226 |       0.77794  |             0.944951 |          0.972152 |               0.770833 |  123 |   73 |   35 |  529 |

## Dosyalar

- `predictions/panel_best_full_oof_predictions.csv` - 3802 satir
- `predictions/panel_best_dev_predictions.csv` - 3042 satir
- `predictions/panel_best_holdout_predictions.csv` - 760 satir
- `metrics/panel_best_full_run_metrics.csv`
- `metrics/panel_best_holdout_summary.csv`
- `manifests/panel_best_full_run_manifest.json`
