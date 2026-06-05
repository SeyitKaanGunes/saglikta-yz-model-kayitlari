# MASTER + PAH Signature Feature Run

Bu kosu rapor yazimi degil; hata imzasindan turetilen yeni feature/weight denemesidir.

Baseline router macro F1/MCC: `0.8275 / 0.7300`
Baseline MASTER MCC: `0.5871`, PAH MCC: `0.6474`

## Candidate Summary

| candidate | seed | macro_f1 | macro_mcc | master_f1 | master_mcc | master_precision | pah_f1 | pah_mcc | pah_recall | kanser_f1 | cftr_f1 | guardrail_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sig_panelte_neg20_d4_l232 | 7 | 0.7803 | 0.6406 | 0.5841 | 0.5207 | 0.4615 | 0.8212 | 0.5250 | 0.9118 | 0.8269 | 0.8889 | False |
| sig_panelte_master_pah_guard_d5 | 7 | 0.7754 | 0.6328 | 0.5792 | 0.5122 | 0.4638 | 0.8258 | 0.5331 | 0.9412 | 0.8077 | 0.8889 | False |
| sig_panelte_master_pah_guard_d5 | 42 | 0.7623 | 0.6383 | 0.5193 | 0.4338 | 0.4796 | 0.8345 | 0.5935 | 0.8529 | 0.7921 | 0.9032 | False |
| sig_panelte_neg30_d4_l240 | 7 | 0.7701 | 0.6238 | 0.5625 | 0.4845 | 0.4954 | 0.8212 | 0.5250 | 0.9118 | 0.8077 | 0.8889 | False |
| sig_panelte_neg30_d4_l240 | 42 | 0.7644 | 0.6227 | 0.5196 | 0.4330 | 0.4380 | 0.8366 | 0.5673 | 0.9412 | 0.8125 | 0.8889 | False |
| sig_panelte_neg20_d4_l232 | 42 | 0.7550 | 0.6274 | 0.5057 | 0.4334 | 0.3708 | 0.8276 | 0.5569 | 0.8824 | 0.8200 | 0.8667 | False |
