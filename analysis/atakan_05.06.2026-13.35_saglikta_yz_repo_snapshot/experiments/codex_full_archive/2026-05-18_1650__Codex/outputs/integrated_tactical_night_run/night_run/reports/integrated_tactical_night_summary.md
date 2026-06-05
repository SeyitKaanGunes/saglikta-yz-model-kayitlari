# Integrated Tactical Night Run Summary

Bu klasor teslim raporu degil; raporlardan cikan mantikli taktiklerin skor deneyidir.

## Best Balanced Row

- Candidate: `hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_precision_guarded` seed `7`.
- Decision score: `0.7192`.
- Proxy: `0.8655`.
- Official-like F1/MCC/Precision: `0.6250` / `0.5600` / `0.5505`.
- KANSER/PAH/CFTR: `0.8036` / `0.8312` / `0.8750`.
- Proxy pass / robust pass / eligible: `False` / `True` / `True`.

## Best Proxy And Official-Like

- Best proxy: `hidden_proxy_guard_scoremax_d5_l236_density_ratio_clip20` seed `7`, proxy `0.8697`, KANSER `0.8182`.
- Best official-like: `integrated_correlation_pruned_rank_ensemble` seed `aggregate`, official-like `0.6592/0.5396`, KANSER `0.7826`.

## Exported Artifacts

- Best single: `models/best_integrated_single.cbm`.
- Ensemble manifest: `manifests/best_integrated_ensemble.json`.

## Top Candidate Summary

| candidate | leaderboard_proxy | official_like_f1 | official_like_mcc | official_like_precision | kanser_f1 | balanced_decision_score |
| --- | --- | --- | --- | --- | --- | --- |
| integrated_correlation_pruned_probability_ensemble | 0.8585 | 0.6580 | 0.5377 | 0.5894 | 0.8108 | 0.7236 |
| hidden_random_16_score_max_stats_panel_weighted_all_labeled_d4_advprune_top10 | 0.8557 | 0.5589 | 0.4831 | 0.4894 | 0.7984 | 0.6494 |
| hidden_random_16_score_max_stats_panel_weighted_all_labeled_d4 | 0.8537 | 0.5671 | 0.4942 | 0.4746 | 0.8031 | 0.6477 |
| hidden_random_17_friend_pairs_plus_ours_panel_weighted_all_labeled_d4 | 0.8553 | 0.5650 | 0.4905 | 0.4770 | 0.7973 | 0.6463 |
| hidden_random_17_friend_pairs_plus_ours_panel_weighted_all_labeled_d4_precision_guarded | 0.8545 | 0.5638 | 0.4881 | 0.4900 | 0.7922 | 0.6458 |
| hidden_random_21_score_max_stats_official_hardened_all_labeled_d4 | 0.8555 | 0.5603 | 0.4835 | 0.4761 | 0.7930 | 0.6439 |
| hidden_random_16_score_max_stats_panel_weighted_all_labeled_d4_precision_guarded | 0.8547 | 0.5595 | 0.4856 | 0.4650 | 0.8015 | 0.6424 |
| hidden_anchor_scoremax_balanced_d5_density_ratio_clip20 | 0.8579 | 0.5681 | 0.4944 | 0.5009 | 0.7829 | 0.6386 |
| hidden_random_16_score_max_stats_panel_weighted_all_labeled_d4_native_nan | 0.8577 | 0.5639 | 0.4917 | 0.4847 | 0.7948 | 0.6326 |
| hidden_anchor_scoremax_balanced_d5 | 0.8597 | 0.5606 | 0.4850 | 0.4843 | 0.7974 | 0.6319 |
