# Unified Score Boost Summary

Arkadaş repo fikirleri bizim leakage-safe pipeline içinde yeniden denendi.

## Best Balanced Candidate

- Candidate: `unified_scoremax_te_panelweighted` seed `7`.
- Balanced decision score: `0.7400`.
- Leaderboard proxy: `0.8599`.
- Official-like F1/MCC: `0.6009` / `0.5409`.
- Panel mean/KANSER F1: `0.8266` / `0.8108`.

## Exported Artifacts

- Best single: `models/best_unified_single.cbm`.
- Ensemble manifest: `ensemble_manifest.json`.

## Baseline Guardrails

- Previous proxy: `0.8672`.
- Previous official-like F1/MCC: `0.5846` / `0.5116`.
- Previous KANSER F1: `0.8000`.
- Hard-negative official-like F1/MCC: `0.6009` / `0.5365`.

## Diagnostic Top-Rate Policy

| panel | multiplier | rate | f1 | mcc |
| --- | ---: | ---: | ---: | ---: |
| CFTR | 3.25 | 0.5417 | 0.8693 | 0.7303 |
| KANSER | 2.50 | 0.4167 | 0.7947 | 0.6951 |
| PAH | 2.50 | 0.7143 | 0.8145 | 0.5044 |
