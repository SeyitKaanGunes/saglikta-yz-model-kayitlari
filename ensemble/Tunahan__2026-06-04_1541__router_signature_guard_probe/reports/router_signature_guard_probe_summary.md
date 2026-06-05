# Router Signature Guard Probe

Bu kosu mevcut router modelini degistirmez; yalniz pozitif tahminleri geri cevirebilen ikinci asama guard dener.

| panel | split_name | guard_name | tn | fp | fn | tp | precision | recall | specificity | f1 | mcc | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MASTER | official_like_master | logistic_guard | 475 | 25 | 33 | 50 | 0.6667 | 0.6024 | 0.9500 | 0.6329 | 0.5765 | guard_threshold=0.330 |
| MASTER | official_like_master | base_router | 460 | 40 | 24 | 59 | 0.5960 | 0.7108 | 0.9200 | 0.6484 | 0.5871 | baseline |
| MASTER | official_like_master | extratrees_guard | 471 | 29 | 25 | 58 | 0.6667 | 0.6988 | 0.9420 | 0.6824 | 0.6284 | guard_threshold=0.350 |
| MASTER | official_like_master | base_router | 460 | 40 | 24 | 59 | 0.5960 | 0.7108 | 0.9200 | 0.6484 | 0.5871 | baseline |
| PAH | panel_no_overlap | base_router | 35 | 14 | 6 | 62 | 0.8158 | 0.9118 | 0.7143 | 0.8611 | 0.6474 | baseline |
| PAH | panel_no_overlap | logistic_oof_guard_t0.15 | 39 | 10 | 11 | 57 | 0.8507 | 0.8382 | 0.7959 | 0.8444 | 0.6324 | OOF diagnostic only |
| PAH | panel_no_overlap | logistic_oof_guard_t0.25 | 41 | 8 | 12 | 56 | 0.8750 | 0.8235 | 0.8367 | 0.8485 | 0.6544 | OOF diagnostic only |
| PAH | panel_no_overlap | logistic_oof_guard_t0.35 | 42 | 7 | 13 | 55 | 0.8871 | 0.8088 | 0.8571 | 0.8462 | 0.6583 | OOF diagnostic only |
| PAH | panel_no_overlap | logistic_oof_guard_t0.45 | 43 | 6 | 14 | 54 | 0.9000 | 0.7941 | 0.8776 | 0.8438 | 0.6630 | OOF diagnostic only |
| PAH | panel_no_overlap | logistic_oof_guard_t0.55 | 44 | 5 | 14 | 54 | 0.9153 | 0.7941 | 0.8980 | 0.8504 | 0.6829 | OOF diagnostic only |
