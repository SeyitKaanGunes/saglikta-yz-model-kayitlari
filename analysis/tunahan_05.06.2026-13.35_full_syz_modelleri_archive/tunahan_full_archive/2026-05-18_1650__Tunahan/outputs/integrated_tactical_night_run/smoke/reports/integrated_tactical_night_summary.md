# Integrated Tactical Night Run Summary

Bu klasor teslim raporu degil; raporlardan cikan mantikli taktiklerin skor deneyidir.

## Best Balanced Row

- Candidate: `unified_scoremax_te_panelweighted_precision_guarded` seed `7`.
- Decision score: `0.7038`.
- Proxy: `0.8614`.
- Official-like F1/MCC/Precision: `0.6000` / `0.5383` / `0.4818`.
- KANSER/PAH/CFTR: `0.8036` / `0.8052` / `0.8750`.
- Proxy pass / robust pass / eligible: `False` / `False` / `False`.

## Best Proxy And Official-Like

- Best proxy: `hidden_proxy_guard_scoremax_d5_l236` seed `7`, proxy `0.8684`, KANSER `0.8108`.
- Best official-like: `integrated_correlation_pruned_rank_ensemble` seed `aggregate`, official-like `0.6070/0.5400`, KANSER `0.7759`.

## Exported Artifacts

- Best single: `models/best_integrated_single.cbm`.
- Ensemble manifest: `manifests/best_integrated_ensemble.json`.

## Top Candidate Summary

| candidate | leaderboard_proxy | official_like_f1 | official_like_mcc | official_like_precision | kanser_f1 | balanced_decision_score |
| --- | --- | --- | --- | --- | --- | --- |
| unified_scoremax_te_panelweighted_precision_guarded | 0.8614 | 0.6000 | 0.5383 | 0.4818 | 0.8036 | 0.7038 |
| integrated_correlation_pruned_probability_ensemble | 0.8606 | 0.5963 | 0.5327 | 0.4815 | 0.8108 | 0.7025 |
| hidden_proxy_guard_scoremax_d5_l236 | 0.8684 | 0.5888 | 0.5216 | 0.4809 | 0.8108 | 0.7011 |
| unified_scoremax_te_panelweighted_native_nan | 0.8565 | 0.5943 | 0.5278 | 0.4884 | 0.8108 | 0.7000 |
| hidden_proxy_guard_scoremax_d5_l236_native_nan | 0.8554 | 0.5810 | 0.5104 | 0.4803 | 0.8036 | 0.6913 |
| unified_scoremax_te_panelweighted | 0.8599 | 0.6009 | 0.5409 | 0.4786 | 0.8108 | 0.6849 |
| hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20 | 0.8614 | 0.5622 | 0.4842 | 0.5098 | 0.8108 | 0.6847 |
| unified_scoremax_te_panelweighted_density_ratio_clip20 | 0.8620 | 0.5847 | 0.5268 | 0.4510 | 0.8182 | 0.6785 |
| unified_scoremax_te_panelweighted_advprune_top10 | 0.8582 | 0.5919 | 0.5294 | 0.4714 | 0.8000 | 0.6778 |
| hidden_proxy_guard_scoremax_d5_l236_precision_guarded | 0.8654 | 0.5727 | 0.5065 | 0.4514 | 0.8108 | 0.6716 |
