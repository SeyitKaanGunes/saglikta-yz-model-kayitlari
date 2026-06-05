# Tactical Score Sprint Summary

Bu klasor teslim raporu degil; raporlardan cikan denenebilir skor taktiklerinin sonucudur.

## Best Rows

| candidate | seed | stage | leaderboard_proxy | official_like_f1 | official_like_mcc | official_like_precision | kanser_f1 | proxy_track_pass | robust_track_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unified_scoremax_te_panelweighted | 7 | base | 0.8599 | 0.6009 | 0.5409 | 0.4786 | 0.8108 | False | False |
| hidden_proxy_guard_scoremax_d5_l236 | 7 | base | 0.8684 | 0.5888 | 0.5216 | 0.4809 | 0.8108 | False | False |
| hidden_proxy_guard_scoremax_d5_l236_advprune_top10 | 7 | advprune | 0.8628 | 0.5899 | 0.5241 | 0.4776 | 0.7965 | False | False |
| tactical_extratrees_friend_pairs | 7 | base | 0.8192 | 0.4979 | 0.4142 | 0.3797 | 0.6567 | False | False |
| unified_scoremax_te_panelweighted_cal_isotonic | 7 | calibration |  | 0.5982 | 0.5379 | 0.4752 | 0.7500 | False | False |
| unified_scoremax_te_panelweighted_cal_sigmoid | 7 | calibration |  | 0.5826 | 0.5208 | 0.4558 | 0.7258 | False | False |
| hidden_proxy_guard_scoremax_d5_l236_cal_sigmoid | 7 | calibration |  | 0.5888 | 0.5216 | 0.4809 | 0.7143 | False | False |
| hidden_proxy_guard_scoremax_d5_l236_cal_isotonic | 7 | calibration |  | 0.5204 | 0.4583 | 0.3763 | 0.7438 | False | False |
| tactical_probability_average | stack | stacking |  | 0.6009 | 0.5409 | 0.4786 |  | False | False |
| tactical_oof_stacking | stack | stacking |  | 0.5872 | 0.5211 | 0.4741 |  | False | False |

## Adversarial Validation

| panel | domain_auc |
| --- | --- |
| CFTR | 0.9146 |
| KANSER | 0.6433 |
| PAH | 0.9670 |
