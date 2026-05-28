# F1 preserving MCC exploration - 28.05.2026

## Sonuç
MCC'yi artırmak için en iyi sinyal, panel bazında tek bir aileye bağlı kalmadan raw ve rank-transform adaylarını karıştırmak oldu.

## Ana Karşılaştırma
| Run | Kullanım | Macro F1 | Macro MCC | Pooled F1 | Pooled MCC | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ensemble/seyitkaangunes_28.05.2026-12.20` | Önceki en iyi rank-refined baseline | 0.924191 | 0.619309 | 0.903215 | 0.570905 | 510 | 475 | 106 | 2711 |
| `ensemble/seyitkaangunes_28.05.2026-16.33` | Macro F1 düşmesin, MCC artsın | 0.924200 | 0.620874 | 0.903484 | 0.572609 | 513 | 472 | 107 | 2710 |
| `ensemble/seyitkaangunes_28.05.2026-16.47` | Pooled F1 düşmesin, pooled MCC maksimize | 0.924142 | 0.621178 | 0.903237 | 0.575221 | 532 | 453 | 124 | 2693 |

## Yorum
- `16.33`, en temiz aday: baseline'a göre macro F1 de pooled F1 de düşmedi; MCC iki tarafta da arttı.
- `16.47`, negatifleri daha iyi yakalıyor: FP `475 -> 453`, pooled MCC `0.570905 -> 0.575221`; fakat macro F1 baseline'a göre `0.000049` düşük.
- Eğer resmi F1 macro/panel ortalamasıysa veya risk almak istemiyorsak `16.33`.
- Eğer resmi F1 pooled/global ise ve MCC'yi daha çok önemsiyorsak `16.47`.

## Seçilen Yön
Final çizgide `16.33` ana aday olarak tutulmalı. `16.47` ise MCC/FP azaltma odaklı alternatif aday.
