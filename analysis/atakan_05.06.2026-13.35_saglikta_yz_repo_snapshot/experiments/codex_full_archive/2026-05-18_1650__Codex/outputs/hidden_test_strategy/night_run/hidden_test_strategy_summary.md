# Hidden Test Balanced Strategy Summary

Hidden test verisi görülmeyeceği için seçim dengeli skor kuralıyla yapıldı.

## Best Balanced Candidate

- Candidate: `hidden_proxy_guard_scoremax_d5_l236` seed `7`.
- Decision score: `0.6482`.
- Proxy: `0.8684`.
- Official-like F1/MCC/Precision: `0.5888` / `0.5216` / `0.4809`.
- Panel mean/KANSER/Worst: `0.8397` / `0.8108` / `0.8108`.
- Main eligible: `False`.

## Alternative Leaders

- Best proxy: `hidden_random_39_score_max_stats_hard_negative_reweighted_all_d5` seed `7`, proxy `0.8712`, official-like `0.5455/0.4659`, KANSER `0.7928`.
- Best official-like: `hidden_proxy_guard_scoremax_d4_l224` seed `404`, official-like `0.6289/0.5651`, KANSER `0.7119`.

## Baselines

- Previous proxy leader: proxy `0.8672`, official-like `0.5846/0.5116`, KANSER `0.8000`.
- Unified balanced: proxy `0.8599`, official-like `0.6009/0.5409`, KANSER `0.8108`.
- Hard-negative official-like anchor: `0.6009/0.5365`.

## Exported

- Best single: `models/best_hidden_balanced_single.cbm`.
- Ensemble manifest: `ensemble_manifest.json`.

## Candidate Mean Top 10

| candidate | proxy | official F1 | official MCC | KANSER | decision |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hidden_random_16_score_max_stats_panel_weighted_all_labeled_d4` | 0.8517 | 0.5355 | 0.4568 | 0.7800 | 0.5474 |
| `hidden_proxy_guard_scoremax_d5_l236` | 0.8541 | 0.5326 | 0.4524 | 0.7563 | 0.5354 |
| `hidden_anchor_scoremax_balanced_d5` | 0.8525 | 0.5407 | 0.4623 | 0.7679 | 0.5353 |
| `hidden_random_17_friend_pairs_plus_ours_panel_weighted_all_labeled_d4` | 0.8515 | 0.5340 | 0.4535 | 0.7713 | 0.5342 |
| `hidden_random_21_score_max_stats_official_hardened_all_labeled_d4` | 0.8535 | 0.5345 | 0.4550 | 0.7733 | 0.5336 |
| `hidden_random_27_drop90_with_missing_flags_hidden_balanced_all_d4` | 0.8487 | 0.5257 | 0.4420 | 0.7772 | 0.5259 |
| `hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5` | 0.8511 | 0.5362 | 0.4541 | 0.7634 | 0.5184 |
| `hidden_proxy_guard_scoremax_d4_l224` | 0.8490 | 0.5312 | 0.4519 | 0.7336 | 0.5124 |
| `hidden_random_39_score_max_stats_hard_negative_reweighted_all_d5` | 0.8572 | 0.5152 | 0.4351 | 0.7599 | 0.5087 |
| `hidden_probability_ensemble` | 0.8534 | 0.5274 | 0.4440 | 0.7675 | 0.5022 |
