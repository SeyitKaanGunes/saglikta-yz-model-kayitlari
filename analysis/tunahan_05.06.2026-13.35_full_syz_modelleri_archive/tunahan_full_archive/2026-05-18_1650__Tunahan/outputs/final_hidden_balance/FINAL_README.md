# Final Hidden-Balance Package

This is the single safe final package selected by the hidden-test balance gate.

## Decision

- Selected candidate: `integrated_correlation_pruned_probability_ensemble`
- Selection reason: `fallback_baseline_no_challenger_passed_gate`
- Package mode: `global_probability_ensemble`
- Balanced decision score: `0.7236`
- Leaderboard proxy: `0.8585`
- Official-like F1/MCC/precision: `0.6580` / `0.5377` / `0.5894`
- KANSER / worst-panel F1: `0.8108` / `0.8108`

## Predict

```bash
.venv/bin/python src/predict_teknofest.py path/to/test.csv \
  --model-mode ensemble --ensemble-manifest outputs/final_hidden_balance/manifests/final_safe_ensemble.json \
  --threshold-mode global \
  --output outputs/final_hidden_balance/predictions/test_predictions.csv
```

## Reproduce Package

```bash
.venv/bin/python src/final_hidden_balance_package.py \
  --data-root . \
  --source-run outputs/integrated_tactical_night_run/night_run \
  --output-dir outputs/final_hidden_balance
```

## Optional Full Night Run Refresh

```bash
.venv/bin/python src/final_hidden_balance_package.py \
  --data-root . \
  --source-run outputs/integrated_tactical_night_run/night_run \
  --output-dir outputs/final_hidden_balance \
  --refresh-source-run
```

## Guardrails

- Final thresholds are global; panel thresholds are not promoted.
- Panel no-overlap oracle thresholds are not used in the final policy.
- `Variant_ID` and `Label` are forbidden in final schema feature lists.

## Smoke Metrics

| dataset | rows | threshold | positive_rate | f1 | mcc | precision | recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MASTER | 2931 | 0.650 | 0.5244 | 0.7960 | 0.5253 | 0.9545 | 0.6826 |
| KANSER | 388 | 0.650 | 0.6160 | 0.9073 | 0.7443 | 0.9623 | 0.8582 |
| PAH | 372 | 0.650 | 0.4946 | 0.7328 | 0.3991 | 0.9837 | 0.5839 |
| CFTR | 111 | 0.650 | 0.5045 | 0.7671 | 0.4874 | 1.0000 | 0.6222 |
