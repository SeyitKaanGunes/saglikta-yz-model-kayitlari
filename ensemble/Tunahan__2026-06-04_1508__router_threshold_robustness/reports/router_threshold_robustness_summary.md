# Router Threshold Robustness Search

Bu kosu yeni model egitmez; mevcut deployable panel-router modellerini sabit tutar ve coklu seed validation havuzunda threshold stabilitesi arar.

## Before / After

| Metric | Current | Robust threshold | Delta |
|---|---:|---:|---:|
| macro_f1 | 0.7334 | 0.7511 | +0.0177 |
| macro_mcc | 0.5897 | 0.6024 | +0.0127 |
| macro_precision | 0.7363 | 0.7061 | -0.0302 |
| macro_recall | 0.7466 | 0.8054 | +0.0588 |
| macro_specificity | 0.8430 | 0.7972 | -0.0458 |
| macro_objective | 0.6687 | 0.6842 | +0.0155 |

## Panel Threshold Decisions

| Panel | Current | Selected | Reason | Mean F1 | Mean MCC | Precision | Recall | Specificity |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| MASTER | 0.775 | 0.775 | `locked_current_master_precision_tradeoff` | 0.5061 | 0.4228 | 0.4928 | 0.5226 | 0.9110 |
| PAH | 0.875 | 0.850 | `recall_guarded_objective` | 0.8248 | 0.5425 | 0.7601 | 0.9020 | 0.6054 |
| KANSER | 0.840 | 0.840 | `f1_guarded_objective` | 0.8012 | 0.7032 | 0.7328 | 0.8852 | 0.8488 |
| CFTR | 0.680 | 0.410 | `f1_guarded_objective` | 0.8724 | 0.7410 | 0.8387 | 0.9118 | 0.8235 |

## Decision

Bu threshold policy bir challenger olarak kaydedildi. Strict MASTER precision guardrail gecilmedigi icin mevcut final router'in otomatik yerine gecmez. MASTER modeli/thresholdu mevcut haliyle kilitli tutuldu; PAH recall icin daha dusuk threshold, CFTR icin daha yuksek F1-MCC veren threshold onerildi.
