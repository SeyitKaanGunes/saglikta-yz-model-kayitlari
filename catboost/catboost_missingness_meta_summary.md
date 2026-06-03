# CatBoost missingness meta summary - 03.06.2026

## Amaç
Eski CatBoost seed ensemble (`catboost/seyitkaangunes_28.05.2026-00.10`) üzerine 18.33 mantığıyla ikinci kat missingness-aware meta-model eklemek.

Base model sadece CatBoost kaynaklıdır:
- Panel-specific CatBoost seed ensemble olasılığı.
- Seed bazlı olasılıklar ve seed disagreement feature'ları.
- Satır/prefix missingness oranları.
- Full per-column missing mask.

Meta tahminler fold dışı üretildi; her validation fold için meta-model sadece diğer fold'lardan eğitildi.

## Genel Karşılaştırma
`best_mcc_threshold` satırı kullanılmıştır.

| Run | Macro F1 | Macro MCC | Macro Bal Acc | Pooled F1 | Pooled MCC | Pooled Bal Acc | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `catboost_seed_base` | 0.890391 | 0.551657 | 0.758622 | 0.893394 | 0.535383 | 0.736806 | 527 | 458 | 173 | 2644 |
| `catboost_meta_macro_20.31` | 0.925126 | 0.641923 | 0.798299 | 0.904433 | 0.584293 | 0.756419 | 552 | 433 | 134 | 2683 |
| `catboost_meta_pooled_20.32` | 0.925737 | 0.639516 | 0.791213 | 0.904746 | 0.584699 | 0.755276 | 548 | 437 | 129 | 2688 |
| `ensemble_missing_meta_18.33` | 0.925397 | 0.640323 | 0.782087 | 0.904914 | 0.583165 | 0.751467 | 537 | 448 | 119 | 2698 |
| `ensemble_fp_aware_19.37` | 0.924287 | 0.638990 | 0.794427 | 0.903433 | 0.582166 | 0.758350 | 560 | 425 | 146 | 2671 |

## Panel Sonuçları
### 20.31 macro MCC-constrained
| dataset | meta_model | alpha | F1 | MCC | Bal Acc | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cftr | logreg_l2_full | 0.80 | 0.955056 | 0.774598 | 0.900794 | 18 | 3 | 5 | 85 |
| kanser | extratrees_full_balanced | 0.80 | 0.918728 | 0.715587 | 0.826741 | 82 | 38 | 8 | 260 |
| master | extratrees_full_balanced | 0.60 | 0.897143 | 0.562392 | 0.744693 | 422 | 360 | 108 | 2041 |
| pah | extratrees_full_balanced | 0.90 | 0.929577 | 0.515114 | 0.720968 | 30 | 32 | 13 | 297 |

### 20.32 pooled MCC-constrained
| dataset | meta_model | alpha | F1 | MCC | Bal Acc | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cftr | logreg_l2_full | 0.80 | 0.955056 | 0.774598 | 0.900794 | 18 | 3 | 5 | 85 |
| kanser | extratrees_full_balanced | 0.70 | 0.918440 | 0.715155 | 0.829042 | 83 | 37 | 9 | 259 |
| master | extratrees_full_balanced | 0.60 | 0.897143 | 0.562392 | 0.744693 | 422 | 360 | 108 | 2041 |
| pah | extratrees_full_balanced | 1.00 | 0.932308 | 0.505921 | 0.690323 | 25 | 37 | 7 | 303 |

## Yorum
- CatBoost seed ensemble tek başına `best_mcc_threshold` çizgisinde zayıf kalıyordu; missingness meta-layer bu açığı kapattı.
- `20.31`, macro MCC tarafında en güçlü aday oldu: `0.641923`.
- `20.32`, pooled MCC tarafında en güçlü aday oldu: `0.584699`.
- `cftr` çok ciddi iyileşti: F1 `0.955056`, MCC `0.774598`, sadece `FP=3`, `FN=5`.
- `master` hâlâ asıl problem paneli ama CatBoost-only meta burada da `MCC=0.562392` seviyesine çıktı.
- `pah` için macro ve pooled seçim farklı tradeoff seçiyor: 20.31 daha az FP, 20.32 daha az FN.

## Seçilen Yön
- Resmi skor macro/MCC ağırlıklıysa: `catboost/seyitkaangunes_03.06.2026-20.31`.
- Resmi skor pooled/global MCC veya global dengeye yakınsa: `catboost/seyitkaangunes_03.06.2026-20.32`.
- En yüksek pooled F1 hâlâ çok az farkla `ensemble/seyitkaangunes_28.05.2026-18.33`, fakat CatBoost-only 20.32 pooled MCC'de daha iyi.
