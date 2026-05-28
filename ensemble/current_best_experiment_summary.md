# Current best experiment summary - 28.05.2026

## Kısa Sonuç
Şu an en iyi genel aday `ensemble/seyitkaangunes_28.05.2026-12.20`.

Bu koşu, ham olasılık blend'i yerine panel içi rank-transform uygulanmış base model skorlarını blend ediyor ve `best_f1_threshold` / `best_mcc_threshold` tarafında aynı sonucu veriyor.

`ensemble/seyitkaangunes_28.05.2026-12.24` pooled seçim optimizasyonu da aynı metriğe ulaştı; yani rank aday havuzunda 12.20 seçimi hem macro F1 hem pooled F1 açısından en iyi noktada duruyor.

## Best-F1 Threshold Karşılaştırması
| Run | Macro F1 | Macro MCC | Macro Bal Acc | Pooled F1 | Pooled MCC | Pooled Bal Acc | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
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
- Stacking tek başına zayıf kaldı ve alpha blend testinde stacking ağırlığı tüm panellerde `0.00` seçildi.
- Logit-z transform çalışıyor ama rank transformdan geride kaldı.
- Eğer final sistem custom threshold ile label üretmeye izin veriyorsa en mantıklı aday rank-refined 12.20.
- Eğer threshold kesin olarak 0.5 olmak zorundaysa rank-transform skorlarını kullanmak doğru değil; o durumda raw fixed-threshold çizgisi daha güvenli kalır.
