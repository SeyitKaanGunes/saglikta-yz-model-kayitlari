# Meta-level source blend summary - 03.06.2026

## Amaç
Güçlü ama farklı hata profiline sahip dört OOF tahmin kaynağını panel bazında harmanlamak:

- `ensemble_missing_meta_18_33`: `ensemble/seyitkaangunes_28.05.2026-18.33`
- `ensemble_fp_aware_19_37`: `ensemble/seyitkaangunes_28.05.2026-19.37`
- `catboost_meta_macro_20_31`: `catboost/seyitkaangunes_03.06.2026-20.31`
- `catboost_meta_pooled_20_32`: `catboost/seyitkaangunes_03.06.2026-20.32`

`21.49` pooled MCC-constrained, `21.51` macro MCC-constrained seçimle çalıştı. İkisi de aynı panel kombinasyonunu seçti.

## Genel Sonuç
`best_mcc_threshold` satırı kullanılmıştır.

| Run | Macro F1 | Macro MCC | Macro Bal Acc | Pooled F1 | Pooled MCC | Pooled Bal Acc | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `meta_source_blend_21.49` | 0.928505 | 0.656467 | 0.790954 | 0.906187 | 0.590766 | 0.757026 | 549 | 436 | 122 | 2695 |
| `meta_source_blend_21.51` | 0.928505 | 0.656467 | 0.790954 | 0.906187 | 0.590766 | 0.757026 | 549 | 436 | 122 | 2695 |
| `catboost_meta_pooled_20.32` | 0.925737 | 0.639516 | 0.791213 | 0.904746 | 0.584699 | 0.755276 | 548 | 437 | 129 | 2688 |
| `catboost_meta_macro_20.31` | 0.925126 | 0.641923 | 0.798299 | 0.904433 | 0.584293 | 0.756419 | 552 | 433 | 134 | 2683 |
| `ensemble_missing_meta_18.33` | 0.925397 | 0.640323 | 0.782087 | 0.904914 | 0.583165 | 0.751467 | 537 | 448 | 119 | 2698 |
| `ensemble_fp_aware_19.37` | 0.924287 | 0.638990 | 0.794427 | 0.903433 | 0.582166 | 0.758350 | 560 | 425 | 146 | 2671 |

## Seçilen Panel Blendleri
`21.49` ve `21.51` aynı panel seçimlerini verdi.

| Dataset | Blend | F1 | MCC | Bal Acc | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cftr | `catboost_meta_pooled_20_32:1.00` | 0.955056 | 0.774598 | 0.900794 | 18 | 3 | 5 | 85 |
| kanser | `ensemble_fp_aware_19_37:1.00` | 0.922261 | 0.728799 | 0.832774 | 83 | 37 | 7 | 261 |
| master | `ensemble_missing_meta_18_33:0.05 + ensemble_fp_aware_19_37:0.05 + catboost_meta_pooled_20_32:0.90` | 0.897492 | 0.564612 | 0.746378 | 425 | 357 | 109 | 2040 |
| pah | `ensemble_missing_meta_18_33:0.80 + ensemble_fp_aware_19_37:0.20` | 0.939210 | 0.557859 | 0.683871 | 23 | 39 | 1 | 309 |

## Yorum
- `cftr` için CatBoost missingness-meta en iyi ayrımı veriyor; FP sadece `3`, FN `5`.
- `kanser` için FP-aware ensemble, CatBoost'tan daha iyi MCC/F1 dengesi verdi.
- `master` hâlâ ana zayıf panel, fakat CatBoost pooled kaynağı yüksek ağırlıkla daha iyi genel denge kuruyor.
- `pah` için eski missingness-meta çizgisi hâlâ güçlü; FP-aware kaynakla küçük harman FN'yi `1` seviyesinde tutuyor.
- Full grid `0.02` adımda çok yavaş kaldığı için kayıtlı koşular `0.05` adım kullandı. Sonraki mantıklı çalışma, sadece seçilen ağırlıkların çevresinde lokal fine-grid denemektir.

## Seçilen Yön
Şimdilik en iyi final adayı `ensemble/seyitkaangunes_03.06.2026-21.49` veya aynı skorlu `ensemble/seyitkaangunes_03.06.2026-21.51`.

Bu çizgi hem `18.33` missingness-meta ensemble'ı hem de `20.32` CatBoost missingness-meta çizgisini aynı anda geçiyor.
