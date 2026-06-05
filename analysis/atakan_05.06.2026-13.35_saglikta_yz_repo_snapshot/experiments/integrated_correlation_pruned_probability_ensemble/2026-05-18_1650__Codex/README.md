# integrated_correlation_pruned_probability_ensemble

Date: 2026-05-18 16:50 Europe/Istanbul
Owner: Codex

## Summary

Main robust candidate from the integrated tactical night run. It is a 40-member CatBoost probability ensemble selected with correlation-aware pruning.

## Local scores

- Proxy: `0.8600`
- Official-like F1/MCC: `0.6640 / 0.5493`
- Official-like precision: `0.6259`
- KANSER F1: `0.8108`
- PAH F1: `0.8258`
- CFTR F1: `0.8485`

## Files

- `manifests/best_integrated_ensemble.json`
- `metrics/final_decision_table.csv`
- `metrics/leakage_schema_check.csv`
- `models/`
- `schemas/`

## Notes

Recommended as the main hidden-test candidate when robustness is prioritized over max proxy.
