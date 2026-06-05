# Preprocessing

- Ham egitim CSV'leri local SYZ workspace'ten okunur; repo icine kopyalanmaz.
- `Variant_ID`, `Label` ve panel marker kolonlari feature listesine alinmaz.
- Numeric kolonlar zero+missing-flag veya native-NaN recetesiyle hazirlanir.
- `AL` ve `EK` grup aggregate'leri, row missing/zero oranlari ve AA/CAT pair feature'lari eklenir.
- Categorical kolonlar string'e cevrilir ve eksikler `NA` olarak doldurulur.
- Threshold, prior correction, guard ve cleanlab kararlari yalniz train/tune tarafindan ogrenilir; lockbox etiketi secime sokulmaz.