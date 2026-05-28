# F1 preserving MCC exploration - 28.05.2026

## Sonuç
MCC'yi artırmak için en iyi sinyal, panel bazında tek bir aileye bağlı kalmadan raw ve rank-transform adaylarını karıştırmak oldu.

## Ana Karşılaştırma
| Run | Kullanım | Macro F1 | Macro MCC | Pooled F1 | Pooled MCC | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ensemble/seyitkaangunes_28.05.2026-12.20` | Önceki en iyi rank-refined baseline | 0.924191 | 0.619309 | 0.903215 | 0.570905 | 510 | 475 | 106 | 2711 |
| `ensemble/seyitkaangunes_28.05.2026-16.33` | Macro F1 düşmesin, MCC artsın | 0.924200 | 0.620874 | 0.903484 | 0.572609 | 513 | 472 | 107 | 2710 |
| `ensemble/seyitkaangunes_28.05.2026-16.47` | Pooled F1 düşmesin, pooled MCC maksimize | 0.924142 | 0.621178 | 0.903237 | 0.575221 | 532 | 453 | 124 | 2693 |
| `ensemble/seyitkaangunes_28.05.2026-17.05` | 16.47 çevresinde maksimum MCC | 0.924191 | 0.621444 | 0.903388 | 0.576051 | 533 | 452 | 124 | 2693 |
| `ensemble/seyitkaangunes_28.05.2026-17.10` | 16.33 F1 korunarak yüksek MCC | 0.924225 | 0.621369 | 0.903485 | 0.575844 | 530 | 455 | 121 | 2696 |
| `ensemble/seyitkaangunes_28.05.2026-17.51` | Extended transform macro/MCC adayı | 0.924437 | 0.628062 | 0.903226 | 0.580198 | 555 | 430 | 143 | 2674 |

## Yorum
- `17.10`, yeni ana aday: `16.33` ile aynı F1 güvenliğini korurken pooled MCC'yi `0.572609 -> 0.575844` artırdı.
- `17.05`, MCC maksimum aday: pooled MCC `0.576051`; fakat pooled F1 `17.10` ve `16.33` altına indiği için daha agresif alternatif.
- `17.51`, macro tarafında en güçlü aday: Macro F1 `0.924437`, Macro MCC `0.628062`, FP `430`; fakat pooled F1 `17.10` altına indiği için resmi hesap pooled ise daha riskli.
- `16.33`, artık güvenli yedek aday.
- `16.47`, `17.05` tarafından domine edildiği için sadece ara deney olarak kalmalı.
- Threshold tarama kodu stabil threshold yazacak şekilde düzeltildi; çok yakın skorlar yüzünden CSV sonrası bir satırlık eşik kayması riski azaltıldı.

## Seçilen Yön
Final çizgide resmi F1 pooled/global ise `17.10` ana aday olarak tutulmalı. Resmi F1 macro/panel ortalamasıysa veya MCC/FP azaltma daha önemliyse `17.51` en güçlü aday.
