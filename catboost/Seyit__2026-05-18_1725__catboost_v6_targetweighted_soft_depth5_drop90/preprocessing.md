# Preprocessing

Bu dosya arkadas repo metadata'sindan ozetlenmistir.

1. Ham yarisma feature kolonlari kullanildi.
2. `Variant_ID` ve `Label` model feature listesine alinmadi.
3. Eksiklik orani yuksek kolonlar icin Drop90 yaklasimi uygulandi.
4. Metadata icindeki `feature_cols` model feature sirasi olarak tutuldu.
5. Metadata icindeki `cat_cols` kategorik feature listesi olarak tutuldu.
6. Target-weighted soft agirlik fikri ve depth5 CatBoost ayari denendi.
7. CatBoost modeli `.cbm` olarak kaydedildi.

Detayli feature listesi, CatBoost parametreleri ve threshold bilgisi `models/metadata.json` icindedir.

