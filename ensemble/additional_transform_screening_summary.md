# Additional transform screening - 28.05.2026

## Denenen Transformlar
Yeni transformlar eklendi:
- `rank_sqrt`
- `rank_square`
- `rank_logit_z_sigmoid`
- `minmax`
- `z_sigmoid`

## Screening Sonuçları
`rank_sqrt` tek başına güçlü F1 sinyali verdi:
- Macro F1: `0.924367`
- Pooled F1: `0.903494`
- Macro MCC: `0.620091`

`rank_square` tek başına zayıf kaldı ama PAH tarafında MCC/FP azaltma için işe yarayan aday üretti.

`minmax` ve `z_sigmoid` genel olarak 17.10/17.51 çizgisinin gerisinde kaldı.

`rank_logit_z_sigmoid`, `rank_sqrt` ile benzer seviyede sonuç verdi; ayrı tam run açılmadı çünkü yeni en iyi mixed seçim 17.51 zaten `rank_sqrt` ve `rank_square` adaylarını kullanarak daha iyi sonucu yakaladı.

## Yeni En İyi Mixed Sonuç
`ensemble/seyitkaangunes_28.05.2026-17.51`:
- Macro F1: `0.924437`
- Macro MCC: `0.628062`
- Pooled F1: `0.903226`
- Pooled MCC: `0.580198`
- Confusion: `TN=555`, `FP=430`, `FN=143`, `TP=2674`

Bu aday, 17.10'a göre MCC ve FP tarafında daha iyi ama pooled F1 tarafında biraz daha riskli.
