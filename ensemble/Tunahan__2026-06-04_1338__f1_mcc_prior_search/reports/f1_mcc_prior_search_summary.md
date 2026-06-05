# F1-MCC Official Prior Search Summary

Bu kosu model/preprocessing/threshold kararini resmi test oranina benzeyen validation lockbox uzerinden verir.

## Best Search Candidate

- Candidate: `f1mcc_panelte_negw30_d4` calibration `sigmoid`.
- Objective: `0.5954`.
- Macro F1/MCC/Precision: `0.6672` / `0.5821` / `0.5989`.
- MASTER MCC/Precision: `0.4255` / `0.4415`.
- PAH MCC/Recall: `0.4720` / `0.7188`.
- Eligible main: `False`.

## Router Before / After

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| macro_f1 | 0.8275 | 0.6672 | -0.1603 |
| macro_mcc | 0.7300 | 0.5821 | -0.1479 |
| master_mcc | 0.5871 | 0.4255 | -0.1616 |
| pah_mcc | 0.6474 | 0.4720 | -0.1754 |

## Final Manifest

- Selection reason: `fallback_to_exported_panel_router`.
- Manifest: `outputs/f1_mcc_prior_search/manifests/final_f1_mcc_router_manifest.json`.
