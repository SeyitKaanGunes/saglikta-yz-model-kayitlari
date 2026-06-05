# Preprocessing

Bu koşuda temel preprocessing mevcut Tunahan pipeline'iyle uyumludur.

## Ortak Adımlar

1. Ham panel CSV dosyalari okunur.
2. `Variant_ID` satir kimligi olarak tutulur, model feature listesine alinmaz.
3. `Label` yalniz egitim/validation metrigi icin kullanilir, model feature listesine alinmaz.
4. Kategorik kolonlar string olarak islenir; eksikler `NA` benzeri sabit kategoriye cevrilir.
5. Numerik kolonlar sayiya cevrilir.
6. Eksik deger stratejisine gore missing flag ve fill degerleri uygulanir.
7. AL/EK/numeric aggregate feature'lar uretilir.
8. AA/CAT pair ve target-encoding feature'lari leakage-safe sekilde uretilir.
9. Feature subset uygulanir; bu kosuda ana subset `top300`.
10. CatBoost modelleri schema'daki kolon sirasi ile egitilir ve tahmin eder.

## Denenen Reçeteler

- `score_max_stats`
- `panel_feature_plus_te`
- `friend_pairs_plus_ours`
- `score_max_stats__native_nan`

## Denenen Agirlik/Training Pool Varyantlari

- `neg_weight_1_5_all`
- `neg_weight_2_0_all`
- `neg_weight_3_0_all`
- `neg_weight_4_0_all`
- `neg_weight_1_5_panel`
- `neg_weight_2_0_panel`
- `neg_weight_3_0_panel`
- `neg_weight_4_0_panel`

Bu varyantlar testte benign agirliginin artabilecegi varsayimiyla false-positive azaltmayi hedefledi.

## Validation Mantigi

Tum splitler `Variant_ID` group-safe olacak sekilde kuruldu.

Her seed icin uc havuz kullanildi:

- `train`
- `threshold_tune`
- `lockbox_eval`

Threshold ve calibration sadece `threshold_tune` uzerinde secildi. Model secimi `lockbox_eval` uzerinde yapildi.

## Resmi-Oranli Validation Hedefleri

- MASTER: 500 pozitif / 3000 benign benzeri oran
- KANSER: 100 pozitif / 500 benign benzeri oran
- PAH: 100 pozitif / 250 benign benzeri oran
- CFTR: 20 pozitif / 100 benign benzeri oran

Veride benign sayisi sinirli oldugu icin pratikte ayni oran korunarak daha kucuk tune/lockbox ornekleri kullanildi.

## Calibration ve Threshold

- Threshold grid: `0.05 - 0.95`
- Primary threshold objective: `0.55 * F1 + 0.45 * MCC`
- Diagnostic thresholdlar: F1-only, MCC-only, precision-floor, predicted-positive-rate controlled
- Calibration: uncalibrated, sigmoid; isotonic yalniz yeterli ornek varsa diagnostic olarak

