# PAH FN-guarded benign-aware blend search - alperen_04.06.2026-16.01_pah_fn_guarded

## Decision

- Recommendation: `keep_21_35_as_default`
- Source run: `ensemble\alperen_03.06.2026-21.35`
- Locked panels: `cftr`, `kanser`, `master`
- Target panel: `pah`

## Decision Candidates

| Role | Tier | Candidate | Threshold | F1@80 | MCC@80 | Specificity | FP | FN |
|---|---|---|---:|---:|---:|---:|---:|---:|
| recall_safe_default | fallback_best_cost | `current_21_35` | 0.020000 | 0.925496 | 0.552512 | 0.370968 | 39 | 1 |
| final_prior_candidate | fallback_best_cost | `current_21_35` | 0.020000 | 0.925496 | 0.552512 | 0.370968 | 39 | 1 |
| specificity_heavy_alternative | specificity_heavy | `raw_current_21_35:0.950+catboost_catboost_seyitkaangunes_27_05_2026-22_57:0.050` | 0.071303 | 0.925870 | 0.556597 | 0.419355 | 36 | 4 |

## PAH Default vs 21.35

| Metric | 21.35 | Selected default | Delta |
|---|---:|---:|---:|
| f1 | 0.939210 | 0.939210 | 0.000000 |
| mcc | 0.557859 | 0.557859 | 0.000000 |
| precision | 0.887931 | 0.887931 | 0.000000 |
| recall | 0.996774 | 0.996774 | 0.000000 |
| specificity | 0.370968 | 0.370968 | 0.000000 |
| f1_prior_80 | 0.925496 | 0.925496 | 0.000000 |
| mcc_prior_80 | 0.552512 | 0.552512 | 0.000000 |
| fp | 39 | 39 | 0 |
| fn | 1 | 1 | 0 |

## Overall Selected Default

| Scope | F1 | MCC | Specificity | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.929138 | 0.656257 | 0.608969 | 0.936695 | 0.649481 | 407 | 142 |
| Pooled | 0.906933 | 0.599809 | 0.586802 | 0.925126 | 0.588720 | 407 | 142 |

## Macro Delta vs 21.35

| F1 delta | MCC delta | Specificity delta | F1@80 delta | MCC@80 delta | FP delta | FN delta |
|---:|---:|---:|---:|---:|---:|---:|
| 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
