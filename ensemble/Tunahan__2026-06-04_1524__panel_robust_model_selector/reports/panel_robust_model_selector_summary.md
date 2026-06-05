# Panel Robust Model Selector

Bu kosu yeni model egitmez; mevcut prediction pool ve deploy edilebilir artifact'ler icinden panel bazli en iyi tekil model + threshold adayini secer.

## Before / After

| Metric | Current router | Robust selector | Delta |
|---|---:|---:|---:|
| macro_f1 | 0.8275 | 0.8275 | +0.0000 |
| macro_mcc | 0.7300 | 0.7300 | +0.0000 |
| macro_precision | 0.8079 | 0.8079 | +0.0000 |
| macro_recall | 0.8540 | 0.8540 | +0.0000 |
| macro_specificity | 0.8854 | 0.8854 | +0.0000 |
| macro_objective | 0.7921 | 0.7921 | +0.0000 |

## Selected Panels

| Panel | Selected model | Threshold | F1 | MCC | Precision | Recall | Specificity | Current? |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MASTER | `hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed404__final` | 0.775 | 0.6484 | 0.5871 | 0.5960 | 0.7108 | 0.9200 | `True` |
| PAH | `hidden_random_31_panel_feature_plus_te_official_hardened_all_labeled_d4__seed42__screen` | 0.875 | 0.8611 | 0.6474 | 0.8158 | 0.9118 | 0.7143 | `True` |
| KANSER | `mcc_pah_recall_safe_friend_d5__seed13__specialist` | 0.850 | 0.8632 | 0.7972 | 0.8200 | 0.9111 | 0.9072 | `True` |
| CFTR | `hidden_anchor_scoremax_balanced_d5_precision_guarded__seed13__final` | 0.685 | 0.9375 | 0.8885 | 1.0000 | 0.8824 | 1.0000 | `True` |

## Decision

Robust selector mevcut router'i anlamli sekilde gecmedigi icin diagnostic kalir.
