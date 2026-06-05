# Exported Panel Router Comparison

Bu karsilastirma validation scoreboard secimlerini deployable artefakt durumuna gore ozetler. Full train tahminleri skor kaniti olarak kullanilmaz.

## Before / After

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| macro_f1 | 0.8114 | 0.8275 | 0.0161 |
| macro_mcc | 0.6991 | 0.7300 | 0.0310 |
| row_weighted_f1 | 0.7029 | 0.7228 | 0.0199 |
| row_weighted_mcc | 0.6110 | 0.6409 | 0.0299 |
| macro_precision | 0.7719 | 0.8079 | 0.0361 |
| macro_recall | 0.8663 | 0.8540 | -0.0122 |
| macro_specificity | 0.8456 | 0.8854 | 0.0398 |
| min_panel_mcc | 0.5638 | 0.5871 | 0.0232 |
| min_panel_f1 | 0.6283 | 0.6484 | 0.0201 |

## Exported Router Panels

| Panel | Candidate | Threshold | F1 | MCC | Precision | Recall | Specificity |
|---|---|---:|---:|---:|---:|---:|---:|
| MASTER | `hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10` | 0.775 | 0.6484 | 0.5871 | 0.5960 | 0.7108 | 0.9200 |
| PAH | `hidden_random_31_panel_feature_plus_te_official_hardened_all_labeled_d4` | 0.875 | 0.8611 | 0.6474 | 0.8158 | 0.9118 | 0.7143 |
| KANSER | `mcc_pah_recall_safe_friend_d5` | 0.840 | 0.8632 | 0.7972 | 0.8200 | 0.9111 | 0.9072 |
| CFTR | `hidden_anchor_scoremax_balanced_d5_precision_guarded` | 0.680 | 0.9375 | 0.8885 | 1.0000 | 0.8824 | 1.0000 |
