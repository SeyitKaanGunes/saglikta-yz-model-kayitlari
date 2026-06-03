# Current best experiment summary - 03.06.2026

## Kısa Sonuç
Şu an ana aday `ensemble/seyitkaangunes_03.06.2026-22.00`.

`22.00`, `21.49` çevresinde `0.01` adımlı lokal refinement ile bulundu. `22.03`, `22.06` ve `22.09` farklı lokal arama ayarlarıyla aynı optimuma geri döndü.

Önceki `21.49/21.51` koşuları farklı seçim modlarıyla çalıştı ama aynı panel kombinasyonunu seçmişti:
- `21.49`: pooled MCC-constrained seçim.
- `21.51`: macro MCC-constrained seçim.

`22.00` için seçilen kaynaklar:
- `cftr`: `catboost/seyitkaangunes_03.06.2026-20.32`.
- `kanser`: `ensemble/seyitkaangunes_28.05.2026-19.37` ağırlıklı, küçük `20.32` katkısıyla.
- `master`: `18.33` + `19.37` + `20.32` blend, CatBoost ağırlıklı.
- `pah`: `18.33` + `19.37` blend, küçük `20.32` katkısıyla.

Güncel aday ayrımı:
- Yeni en güçlü genel aday: `ensemble/seyitkaangunes_03.06.2026-22.00`.
- CatBoost-only güçlü adaylar: `catboost/seyitkaangunes_03.06.2026-20.31` ve `catboost/seyitkaangunes_03.06.2026-20.32`.
- Önceki en güçlü macro/MCC adayı: `ensemble/seyitkaangunes_28.05.2026-18.33`.
- F1-güvenli genel aday: `ensemble/seyitkaangunes_28.05.2026-17.10`.
- Önceki macro/MCC odaklı aday: `ensemble/seyitkaangunes_28.05.2026-17.51`.

`18.33`, `17.51` blend tahminlerinin üstüne missingness-aware ikinci katman koyuyor. Meta tahminler fold dışı üretildiği için validasyonda aynı fold'a label sızıntısı yok. Macro F1 ve macro MCC birlikte yükseldi.

`ensemble/seyitkaangunes_28.05.2026-18.34` pooled seçim moduyla aynı panel kombinasyonunu seçti; bu yüzden `18.33` ile aynı skor çizgisinde.

`cftr` ve `kanser` 18.33'te kilitlenip `master/pah` için FP-aware hibrit seçim de denendi. Detaylı özet: `ensemble/master_pah_fp_aware_hybrid_summary.md`.

CatBoost seed ensemble üstüne missingness-aware meta-layer da denendi. Detaylı özet: `catboost/catboost_missingness_meta_summary.md`.

Meta-level kaynak blend özeti: `ensemble/meta_level_source_blend_summary.md`.

## Best-F1 Threshold Karşılaştırması
| Run | Macro F1 | Macro MCC | Macro Bal Acc | Pooled F1 | Pooled MCC | Pooled Bal Acc | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| local_meta_refine_22.09 | 0.928566 | 0.656703 | 0.791012 | 0.906371 | 0.591521 | 0.757203 | 549 | 436 | 121 | 2696 |
| local_meta_refine_22.06 | 0.928566 | 0.656703 | 0.791012 | 0.906371 | 0.591521 | 0.757203 | 549 | 436 | 121 | 2696 |
| local_meta_refine_22.03 | 0.928566 | 0.656703 | 0.791012 | 0.906371 | 0.591521 | 0.757203 | 549 | 436 | 121 | 2696 |
| local_meta_refine_22.00 | 0.928566 | 0.656703 | 0.791012 | 0.906371 | 0.591521 | 0.757203 | 549 | 436 | 121 | 2696 |
| meta_source_blend_21.51 | 0.928505 | 0.656467 | 0.790954 | 0.906187 | 0.590766 | 0.757026 | 549 | 436 | 122 | 2695 |
| meta_source_blend_21.49 | 0.928505 | 0.656467 | 0.790954 | 0.906187 | 0.590766 | 0.757026 | 549 | 436 | 122 | 2695 |
| catboost_meta_20.32 | 0.925737 | 0.639516 | 0.791213 | 0.904746 | 0.584699 | 0.755276 | 548 | 437 | 129 | 2688 |
| catboost_meta_20.31 | 0.925126 | 0.641923 | 0.798299 | 0.904433 | 0.584293 | 0.756419 | 552 | 433 | 134 | 2683 |
| missing_meta_18.33 | 0.925397 | 0.640323 | 0.782087 | 0.904914 | 0.583165 | 0.751467 | 537 | 448 | 119 | 2698 |
| pooled_fp_aware_19.37 | 0.924287 | 0.638990 | 0.794427 | 0.903433 | 0.582166 | 0.758350 | 560 | 425 | 146 | 2671 |
| macro_fp_aware_19.35 | 0.924741 | 0.639818 | 0.784280 | 0.902996 | 0.580956 | 0.758655 | 562 | 423 | 150 | 2667 |
| macro_mcc_17.51 | 0.924437 | 0.628062 | 0.771558 | 0.903226 | 0.580198 | 0.756344 | 555 | 430 | 143 | 2674 |
| high_mcc_17.10 | 0.924225 | 0.621369 | 0.763399 | 0.903485 | 0.575844 | 0.747559 | 530 | 455 | 121 | 2696 |
| high_mcc_17.05 | 0.924191 | 0.621444 | 0.763704 | 0.903388 | 0.576051 | 0.748549 | 533 | 452 | 124 | 2693 |
| mixed_16.33 | 0.924200 | 0.620874 | 0.763007 | 0.903484 | 0.572609 | 0.741414 | 513 | 472 | 107 | 2710 |
| rank_local_12.20 | 0.924191 | 0.619309 | 0.759563 | 0.903215 | 0.570905 | 0.740069 | 510 | 475 | 106 | 2711 |
| rank_micro_12.23 | 0.924191 | 0.619309 | 0.759563 | 0.903215 | 0.570905 | 0.740069 | 510 | 475 | 106 | 2711 |
| rank_pooled_12.24 | 0.924191 | 0.619309 | 0.759563 | 0.903215 | 0.570905 | 0.740069 | 510 | 475 | 106 | 2711 |
| rank_12.15 | 0.924094 | 0.618772 | 0.759244 | 0.902914 | 0.569238 | 0.739054 | 508 | 477 | 106 | 2711 |
| logit_12.17 | 0.923669 | 0.615912 | 0.758936 | 0.902773 | 0.570490 | 0.742532 | 518 | 467 | 115 | 2702 |
| raw_local_12.00 | 0.923304 | 0.615472 | 0.762776 | 0.903086 | 0.571071 | 0.741389 | 514 | 471 | 110 | 2707 |
| raw_fine_11.29 | 0.923244 | 0.615217 | 0.762718 | 0.902903 | 0.570285 | 0.741212 | 514 | 471 | 111 | 2706 |
| raw_pooled_12.07 | 0.923208 | 0.608623 | 0.752695 | 0.903097 | 0.570035 | 0.739231 | 508 | 477 | 105 | 2712 |
| stacking_12.12 | 0.915971 | 0.569530 | 0.738807 | 0.900618 | 0.559981 | 0.737914 | 511 | 474 | 121 | 2696 |

## Yorum
- Rank-transform + local refinement, ham probability blend'e göre macro F1'i `0.923304 -> 0.924191`, pooled F1'i `0.903086 -> 0.903215` yaptı.
- Raw/rank mixed MCC-constrained seçim, F1'i koruyarak pooled MCC'yi `0.570905 -> 0.575844` seviyesine çıkardı.
- Rank-sqrt/rank-square ek transform havuzu macro MCC'yi `0.628062` seviyesine çıkardı; pooled F1 biraz düştüğü için bu agresif aday.
- Missingness-aware meta layer, `17.51` üstüne macro F1'i `0.924437 -> 0.925397`, macro MCC'yi `0.628062 -> 0.640323`, pooled F1'i `0.903226 -> 0.904914`, pooled MCC'yi `0.580198 -> 0.583165` yaptı.
- CatBoost-only missingness meta layer, CatBoost seed base'e göre çok büyük sıçrama yaptı. `20.31` macro MCC'de `0.641923`, `20.32` pooled MCC'de `0.584699` ile mevcut ensemble-meta çizgisini bazı MCC ölçülerinde geçti.
- `20.32`, `18.33`e göre pooled F1'de çok az düşük (`0.904746` vs `0.904914`) ama pooled MCC'de daha iyi (`0.584699` vs `0.583165`).
- Meta-level kaynak blend, her panelde en iyi davranan kaynağı seçerek yeni zirveyi verdi: `18.33 -> 21.49/21.51` macro F1 `0.925397 -> 0.928505`, macro MCC `0.640323 -> 0.656467`, pooled F1 `0.904914 -> 0.906187`, pooled MCC `0.583165 -> 0.590766`.
- `21.49/21.51`, `20.32`ye göre de pooled F1'i `0.904746 -> 0.906187`, pooled MCC'yi `0.584699 -> 0.590766` yükseltti.
- Lokal refinement, `21.49 -> 22.00` ile FN'yi `122 -> 121` düşürdü; pooled F1 `0.906187 -> 0.906371`, pooled MCC `0.590766 -> 0.591521` oldu.
- `22.03`, `22.06` ve `22.09` aynı sonucu tekrar seçti; yani `22.00` çevresi lokal olarak stabil.
- `17.51`e göre ana kazanç FN tarafında: FP `430 -> 436`, FN `143 -> 121`. Negatifleri daha sert yakalama hedefi varsa ayrıca FP-kısıtlı seçim denenmeli.
- FP-aware hibritlerde `cftr/kanser` 18.33 olarak bırakıldı, `master/pah` değiştirildi. `19.37`, pooled F1'i `17.51` üstünde tutup FP'yi `430 -> 425` düşürüyor; `19.35`, macro F1'i `17.51` üstünde tutup FP'yi `430 -> 423` düşürüyor.
- Stacking tek başına zayıf kaldı ve alpha blend testinde stacking ağırlığı tüm panellerde `0.00` seçildi.
- Logit-z transform çalışıyor ama rank transformdan geride kaldı.
- Eğer final sistem custom threshold ile label üretmeye izin veriyorsa ve resmi F1 pooled/global ise en mantıklı aday `22.00`.
- Resmi F1 macro ise veya MCC ana ikincil hedefse `22.00` en güçlü aday.
- FP azaltma özellikle ödüllendiriliyorsa `19.37` veya ayrı FP-kısıtlı çizgi ayrıca incelenmeli; en iyi F1/MCC dengesi şu an `22.00`.
- Eğer threshold kesin olarak 0.5 olmak zorundaysa rank-transform skorlarını kullanmak doğru değil; o durumda raw fixed-threshold çizgisi daha güvenli kalır.
