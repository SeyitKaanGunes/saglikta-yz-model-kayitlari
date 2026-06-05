# Tactical Score Sprint Summary

Bu klasor teslim raporu degil; raporlardan cikan denenebilir skor taktiklerinin sonucudur.

## Best Rows

| candidate | seed | stage | leaderboard_proxy | official_like_f1 | official_like_mcc | official_like_precision | kanser_f1 | proxy_track_pass | robust_track_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unified_scoremax_te_panelweighted | 7 | base | 0.8599 | 0.6009 | 0.5409 | 0.4786 | 0.8108 | False | False |
| hidden_proxy_guard_scoremax_d5_l236 | 7 | base | 0.8684 | 0.5888 | 0.5216 | 0.4809 | 0.8108 | False | False |
| hidden_proxy_guard_scoremax_d5_l236_advprune_top10 | 7 | advprune | 0.8583 | 0.5979 | 0.5276 | 0.5225 | 0.8036 | False | False |
| unified_scoremax_te_panelweighted_advprune_top10 | 7 | advprune | 0.8597 | 0.5922 | 0.5206 | 0.5521 | 0.8108 | False | False |
| tactical_density_ratio_scoremax_d4 | 7 | base | 0.8560 | 0.5962 | 0.5287 | 0.4960 | 0.8036 | False | False |
| hidden_proxy_guard_scoremax_d5_l236_advprune_top25 | 7 | advprune | 0.8624 | 0.5714 | 0.5036 | 0.4539 | 0.8036 | False | False |
| unified_scoremax_te_panelweighted_advprune_top50 | 7 | advprune | 0.8577 | 0.5650 | 0.4949 | 0.4500 | 0.8108 | False | False |
| unified_scoremax_te_panelweighted_advprune_top25 | 7 | advprune | 0.8602 | 0.5570 | 0.4907 | 0.4286 | 0.8108 | False | False |
| unified_scoremax_te_panelweighted_advprune_top50 | 404 | advprune | 0.8485 | 0.6327 | 0.5701 | 0.5487 | 0.7350 | False | False |
| unified_scoremax_te_panelweighted_advprune_top10 | 404 | advprune | 0.8513 | 0.6186 | 0.5526 | 0.5405 | 0.7568 | False | False |

## Adversarial Validation

| panel | domain_auc |
| --- | --- |
| CFTR | 0.9247 |
| KANSER | 0.6644 |
| PAH | 0.9662 |
