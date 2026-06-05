# Hidden Test Strategy

Bu klasör, resmi test CSV görülmeden hidden test genellemesini güçlendirmek için yapılan dengeli skor deneylerini içerir.

## Ana Sonuç

Yeni tur eski proxy çıpasını az farkla geçti:

| aday | proxy | official-like F1 | official-like MCC | precision | KANSER | karar |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `hidden_proxy_guard_scoremax_d5_l236` seed `7` | 0.8684 | 0.5888 | 0.5216 | 0.4809 | 0.8108 | skor/proxy adayı |
| eski `best_leaderboard_proxy` | 0.8672 | 0.5846 | 0.5116 | n/a | 0.8000 | eski skor çıpası |
| `unified_scoremax_te_panelweighted` seed `7` | 0.8599 | 0.6009 | 0.5409 | n/a | 0.8108 | robust/rapor adayı |

Strict hedefleri aynı anda geçen aday çıkmadı. Bu yüzden final strateji iki adaylı tutulmalı:

- **Skor/proxy teslim adayı:** `hidden_proxy_guard_scoremax_d5_l236`.
- **Robust/jüri savunusu adayı:** `unified_scoremax_te_panelweighted`.

## Üretilen Ana Dosyalar

- `night_run/hidden_test_strategy_summary.md`
- `night_run/metrics/seed_objectives.csv`
- `night_run/metrics/candidate_summary.csv`
- `night_run/metrics/rate_controlled_threshold_metrics.csv`
- `night_run/metrics/precision_guard_thresholds.csv`
- `night_run/models/best_hidden_balanced_single.cbm`
- `night_run/ensemble_manifest.json`

## Doğrulama

- Single prediction smoke geçti.
- Ensemble prediction smoke geçti.
- Tüm export schema'larında `Variant_ID` ve `Label` feature listesinde yok.

