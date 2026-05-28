# Master/PAH FP-aware hybrid summary - 28.05.2026

## Amaç
`cftr` ve `kanser` panellerinde `18.33` çizgisini koruyup, `master` ve `pah` için FP-aware seçim yapmak.

Kilitli paneller:
- `cftr`: `18.33` logreg_l2_full, alpha `0.80`.
- `kanser`: `18.33` extratrees_full_balanced, alpha `0.50`.

Değişken paneller:
- `master`
- `pah`

Constraint referansı: `ensemble/seyitkaangunes_28.05.2026-17.51`.

## Run Karşılaştırması
| Run | Macro F1 | Macro MCC | Macro Bal Acc | Pooled F1 | Pooled MCC | Pooled Bal Acc | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `17.51 baseline` | 0.924437 | 0.628062 | 0.771558 | 0.903226 | 0.580198 | 0.756344 | 555 | 430 | 143 | 2674 |
| `18.33 missing-meta` | 0.925397 | 0.640323 | 0.782087 | 0.904914 | 0.583165 | 0.751467 | 537 | 448 | 119 | 2698 |
| `19.35 macro FP-aware` | 0.924741 | 0.639818 | 0.784280 | 0.902996 | 0.580956 | 0.758655 | 562 | 423 | 150 | 2667 |
| `19.37 pooled FP-aware` | 0.924287 | 0.638990 | 0.794427 | 0.903433 | 0.582166 | 0.758350 | 560 | 425 | 146 | 2671 |
| `19.38 FP-min aggressive` | 0.924521 | 0.639298 | 0.784411 | 0.902340 | 0.579185 | 0.759113 | 565 | 420 | 156 | 2661 |

## Seçilen Paneller
### 19.35 macro FP-aware
| dataset | meta_model | alpha | F1 | MCC | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| cftr | logreg_l2_full | 0.80 | 0.943820 | 0.717845 | 4 | 6 |
| kanser | extratrees_full_balanced | 0.50 | 0.922261 | 0.728799 | 37 | 7 |
| master | extratrees_full_balanced | 0.10 | 0.893674 | 0.554770 | 343 | 136 |
| pah | extratrees_full_balanced | 0.05 | 0.939210 | 0.557859 | 39 | 1 |

### 19.37 pooled FP-aware
| dataset | meta_model | alpha | F1 | MCC | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| cftr | logreg_l2_full | 0.80 | 0.943820 | 0.717845 | 4 | 6 |
| kanser | extratrees_full_balanced | 0.50 | 0.922261 | 0.728799 | 37 | 7 |
| master | histgb_full | 0.60 | 0.894830 | 0.555991 | 352 | 124 |
| pah | baseline | 0.00 | 0.936236 | 0.553324 | 32 | 9 |

### 19.38 FP-min aggressive
| dataset | meta_model | alpha | F1 | MCC | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| cftr | logreg_l2_full | 0.80 | 0.943820 | 0.717845 | 4 | 6 |
| kanser | extratrees_full_balanced | 0.50 | 0.922261 | 0.728799 | 37 | 7 |
| master | extratrees_full_balanced | 0.05 | 0.892794 | 0.552689 | 340 | 142 |
| pah | extratrees_full_balanced | 0.05 | 0.939210 | 0.557859 | 39 | 1 |

## Yorum
- `18.33` hala en iyi genel F1/MCC adayı; fakat FP sayısı `448`.
- `19.35`, macro F1 ve macro MCC'yi `17.51` üstünde tutarken FP'yi `430 -> 423` düşürüyor. Macro odaklı ama negatif-aware alternatif.
- `19.37`, pooled F1'i `17.51` üstünde tutuyor, pooled MCC'yi artırıyor ve FP'yi `430 -> 425` düşürüyor. Resmi skor pooled/global ise en dengeli FP-aware alternatif bu.
- `19.38`, FP'yi en çok azaltıyor (`430 -> 420`), ama pooled F1 ve pooled MCC tarafında daha agresif bir ödün veriyor.

## Seçilen Yön
`cftr` ve `kanser` için `18.33` korunmalı. `master/pah` tarafında:
- genel en iyi skor için `18.33`,
- pooled/global skor ve FP dengesi için `19.37`,
- macro skor ve FP dengesi için `19.35`,
- negatifleri daha sert yakalamak için sadece deneysel olarak `19.38`.
