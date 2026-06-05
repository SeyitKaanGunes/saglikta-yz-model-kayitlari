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

- Best proxy: `hidden_proxy_guard_scoremax_d5_l236` seed `7`, proxy `0.8684`, official-like `0.5888/0.5216`, KANSER `0.8108`.
- Best official-like: `hidden_anchor_scoremax_balanced_d5` seed `7`, official-like `0.5909/0.5267`, KANSER `0.8108`.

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
| `hidden_proxy_guard_scoremax_d5_l236` | 0.8619 | 0.5521 | 0.4839 | 0.7826 | 0.5696 |
| `hidden_anchor_scoremax_balanced_d5` | 0.8586 | 0.5531 | 0.4865 | 0.7859 | 0.5580 |
| `hidden_proxy_guard_scoremax_d4_l224` | 0.8613 | 0.5371 | 0.4618 | 0.7761 | 0.5486 |
| `hidden_probability_ensemble` | 0.8625 | 0.5475 | 0.4718 | 0.7788 | 0.5194 |
| `hidden_rank_average_ensemble` | 0.8453 | 0.5475 | 0.4718 | 0.7619 | 0.5056 |
| `hidden_panel_feature_kanser_guard_d4` | 0.8303 | 0.5426 | 0.4665 | 0.6619 | 0.4708 |
| `hidden_panel_feature_proxy_d4` | 0.8162 | 0.5396 | 0.4615 | 0.5964 | 0.4231 |
