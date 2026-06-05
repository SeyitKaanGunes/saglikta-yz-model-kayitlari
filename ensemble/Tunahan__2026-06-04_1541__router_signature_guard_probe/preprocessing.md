# Preprocessing

Bu run iki ayri katman icerir.

## 1. Error Signature Analysis

- Current router MASTER ve PAH tahminleri okundu.
- `Variant_ID + split` bazinda deduplicate edildi.
- Ham panel CSV'leri sadece analiz icin `Variant_ID` ile join edildi.
- `Variant_ID` ve `Label` model feature'i yapilmadi.
- Hata siniflari uretildi: `TP`, `TN`, `FP`, `FN`.
- AL/EK sayisal kolonlari, CAT/AA kategorikleri ve row-level aggregate imzalari karsilastirildi.

## 2. Signature Guard

Guard modeli base router skorunu ve ham feature'lardan turetilen sızıntısız imza feature'larini kullanir:

- `score`, `signed_margin`, `score_margin`
- secili AL/EK kolonlari icin missing/zero/tiny/high/log_abs feature'lari
- secili kolonlardan missing/zero/tiny/high count aggregate'leri
- `SIG_EK_AL_mean_ratio`
- `SIG_EK_AL_missing_gap`
- `SIG_EK_AL_high_gap`
- `SIG_CAT12_key`
- `SIG_CAT345_key`
- `SIG_AA_key`
- `SIG_CAT_AA_key`
- `SIG_CAT_AA_missing_pattern`

MASTER guard egitimi:

- Train: MASTER `balanced_like_train` predicted-positive satirlari.
- Eval: MASTER `official_like_master`.
- Guard sadece base positive tahminleri 0'a cevirebilir.

PAH guard:

- Sadece OOF diagnostic.
- Recall dustugu icin ana aday yapilmadi.
