# Current best experiment summary - 04.06.2026

## Kısa Sonuç
Şu an iki ayrı karar ekseni var:

- Dengeli genel aday: `ensemble/alperen_04.06.2026-19.57_master_constrained`.
- Dengeli genel referans: `ensemble/seyitkaangunes_03.06.2026-22.00`.
- Score-first / PAH karar çizgisi: `ensemble/alperen_03.06.2026-21.35`, `ensemble/alperen_03.06.2026-20.40`, `ensemble/alperen_03.06.2026-22.45`.
- PAH FN-guarded karar koşusu: `ensemble/alperen_04.06.2026-16.01_pah_fn_guarded`.
- Preprocessing ablation suite: `analysis/alperen_04.06.2026-16.50_preprocessing_ablation`.

`04.06.2026-19.57_master_constrained`, `22.00` üstünde yalnız MASTER panelini değiştirir; CFTR, KANSER ve PAH kilitli kalır. MASTER'da uncertain-band overlay (`0.30-0.70`, kaynak ağırlığı `0.75`, kaynak `alperen_21.35`) seçildi. MASTER FP `357 -> 334`, MCC@80 `0.554198 -> 0.562104`, specificity `0.543478 -> 0.572890`; F1@80 `0.920351 -> 0.919976`, FN `108 -> 123`. Pooled MCC `0.591521 -> 0.599238`, pooled F1 `0.906371 -> 0.907122`. Bu nedenle yeni dengeli genel aday olarak tutulur.

`22.00`, `21.49` çevresinde `0.01` adımlı lokal refinement ile bulundu. `22.03`, `22.06` ve `22.09` farklı lokal arama ayarlarıyla aynı optimuma geri döndü. Bu aday yeni MASTER-constrained koşunun dengeli genel referansı olarak korunur.

`alperen_03.06.2026-21.35`, `20.40` olasılıklarını değiştirmeden panel bazlı threshold seçimini 80/20 pozitif prior varsayımıyla yeniden yapar. Macro F1 ve pooled F1 tarafında güçlüdür, FP sayısı `22.00`dan düşüktür; ancak FN daha yüksektir. Bu nedenle global current-best yerine score-first / PAH recall-safe referans olarak tutulur.

`alperen_03.06.2026-22.45`, yalnız PAH panelini değiştirir. PAH specificity ve `@80` metriklerini artırır; fakat FN `1 -> 4` olduğu için default yapılmaz, specificity-heavy alternatif olarak saklanır.

`analysis/alperen_04.06.2026-16.50_preprocessing_ablation`, missing-indicator, rank-normalized numeric feature, top-k feature selection ve benign-detector overlay adaylarını taradı. Karar `keep_21_35_as_default`. PAH'ta FP azalabilse de FN `1`den `11-18` bandına çıktı ve F1@80/MCC@80 düştü. Macro düzeyde de yeni preprocessing adayları mevcut karar çizgisini geçmedi.

## Aday Rolleri
| Rol | Run | Not |
|---|---|---|
| Dengeli genel aday | `ensemble/alperen_04.06.2026-19.57_master_constrained` | `22.00` üstünde yalnız MASTER değişir; pooled F1/MCC ve MASTER specificity/MCC artar. |
| Dengeli genel referans | `ensemble/seyitkaangunes_03.06.2026-22.00` | Lokal meta refinement base run; yeni adayın karşılaştırma referansı. |
| Score-first yedek | `ensemble/alperen_03.06.2026-20.40` | Pooled F1 en yüksek çizgilerden biri; threshold seçimi daha score-first. |
| PAH recall-safe referans | `ensemble/alperen_03.06.2026-21.35` | PAH FN `1`; FP düşük, FN güvenliği yüksek. |
| PAH specificity-heavy alternatif | `ensemble/alperen_03.06.2026-22.45` | PAH FP azalır, ama FN `4` olduğu için default değil. |
| PAH FN-guarded karar koşusu | `ensemble/alperen_04.06.2026-16.01_pah_fn_guarded` | `FN <= 2` altında daha iyi PAH adayı bulamadı. |
| Preprocessing ablation | `analysis/alperen_04.06.2026-16.50_preprocessing_ablation` | Yeni preprocessing adayları default yapılmadı. |

## Best-F1 Threshold Karşılaştırması
| Run | Macro F1 | Macro MCC | Macro Bal Acc | Pooled F1 | Pooled MCC | Pooled Bal Acc | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| master_constrained_19.57 | 0.928794 | 0.659275 | 0.793816 | 0.907122 | 0.599238 | 0.766216 | 572 | 413 | 136 | 2681 |
| alperen_prior_21.35 | 0.929138 | 0.656257 | 0.787805 | 0.906933 | 0.599809 | 0.768197 | 578 | 407 | 142 | 2675 |
| alperen_pah_prior_22.45 | 0.928998 | 0.655868 | 0.792644 | 0.906839 | 0.600115 | 0.769187 | 581 | 404 | 145 | 2672 |
| alperen_blend_20.40 | 0.928856 | 0.652158 | 0.784511 | 0.906973 | 0.597172 | 0.763550 | 565 | 420 | 131 | 2686 |
| local_meta_refine_22.00 | 0.928566 | 0.656703 | 0.791012 | 0.906371 | 0.591521 | 0.757203 | 549 | 436 | 121 | 2696 |
| meta_source_blend_21.49/21.51 | 0.928505 | 0.656467 | 0.790954 | 0.906187 | 0.590766 | 0.757026 | 549 | 436 | 122 | 2695 |
| catboost_meta_20.32 | 0.925737 | 0.639516 | 0.791213 | 0.904746 | 0.584699 | 0.755276 | 548 | 437 | 129 | 2688 |
| catboost_meta_20.31 | 0.925126 | 0.641923 | 0.798299 | 0.904433 | 0.584293 | 0.756419 | 552 | 433 | 134 | 2683 |
| missing_meta_18.33 | 0.925397 | 0.640323 | 0.782087 | 0.904914 | 0.583165 | 0.751467 | 537 | 448 | 119 | 2698 |
| pooled_fp_aware_19.37 | 0.924287 | 0.638990 | 0.794427 | 0.903433 | 0.582166 | 0.758350 | 560 | 425 | 146 | 2671 |
| macro_fp_aware_19.35 | 0.924741 | 0.639818 | 0.784280 | 0.902996 | 0.580956 | 0.758655 | 562 | 423 | 150 | 2667 |
| macro_mcc_17.51 | 0.924437 | 0.628062 | 0.771558 | 0.903226 | 0.580198 | 0.756344 | 555 | 430 | 143 | 2674 |

## Yorum
- `04.06.2026-19.57_master_constrained`, `22.00` üstünde MASTER specificity/MCC ve pooled MCC kazancı verdiği için dengeli genel adaydır.
- `22.00`, yeni adayın base referansı olarak korunur.
- `21.35`, macro/pooled F1 ve FP tarafında güçlüdür; ancak FN maliyeti daha yüksektir.
- `20.40`, resmi skor yalnız pooled positive F1 ise score-first yedek olarak korunur.
- `22.45`, PAH specificity artışı sağlar ama FN artışı nedeniyle default değildir.
- `analysis/alperen_04.06.2026-16.50_preprocessing_ablation`, yeni preprocessing yönlerinde default yapmaya değer bir aday üretmedi.
- Eğer final sistem custom threshold ile hard label üretmeye izin veriyorsa `22.00`, `21.35` ve `20.40` ayrı karar adayları olarak tutulmalıdır.
- Eğer threshold kesin olarak `0.5` olmak zorundaysa threshold-tuned ensemble kararları yeniden değerlendirilmelidir; bu durumda fixed-threshold uyumlu raw adaylar ayrıca raporlanmalıdır.
