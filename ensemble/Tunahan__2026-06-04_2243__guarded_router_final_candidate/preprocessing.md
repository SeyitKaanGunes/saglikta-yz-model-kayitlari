# Preprocessing

Base prediction akisi mevcut panel-router ile aynidir:

- Ham CSV okunur.
- Panel dosya adindan veya `--panel` argumanindan belirlenir.
- Router manifestindeki panel model/schema secilir.
- `Variant_ID` ve `Label` feature olarak kullanilmaz.
- Schema icindeki numeric fill, missing flag, aggregate, friend feature ve target encoding mapping'leri uygulanir.
- CatBoost olasiligi uretilir.
- Panel threshold uygulanir.

Guard katmani:

- Sadece MASTER panel icin calisir.
- Base prediction pozitif ise guard feature'lari turetilir.
- Guard feature'lari:
  - `score`, `signed_margin`, `score_margin`
  - secili AL/EK kolonlari icin missing/zero/tiny/high/log_abs
  - secili kolon sayac aggregate'leri
  - `SIG_EK_AL_mean_ratio`
  - `SIG_EK_AL_missing_gap`
  - `SIG_EK_AL_high_gap`
  - `SIG_CAT12_key`
  - `SIG_CAT345_key`
  - `SIG_AA_key`
  - `SIG_CAT_AA_key`
  - `SIG_CAT_AA_missing_pattern`
- Guard sadece pozitif tahmini 0'a cevirebilir.
- Guard probability kolonu final pathogenic probability yerine gecmez; ana olasilik aynen korunur.
