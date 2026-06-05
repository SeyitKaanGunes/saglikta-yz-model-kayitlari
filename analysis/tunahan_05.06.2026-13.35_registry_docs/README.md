# SYZ Modelleri

Bu repo TEKNOFEST Saglikta Yapay Zeka model denemelerini model ailesine gore arsivlemek icin duzenlendi.

## Klasor Mantigi

Her model ailesi kok dizinde ayri klasor olarak tutulur:

- `01_CatBoost/`
- `02_XGBoost/`
- `03_LightGBM/`
- `04_ExtraTrees/`
- `05_LogisticRegression/`
- `06_Ensemble/`
- `90_Archive/`
- `99_Shared_Code/`

Her yeni deneme su formatta eklenmelidir:

```text
<MODEL_AILESI>/<Kisi>__<YYYY-MM-DD_HHMM>__<deneme_adi>/
  README.md
  preprocessing.md
  params.json
  results.csv veya final_decision_table.csv
  models/
  schemas/
  manifests/
```

## Guncel En Iyi Adaylar

Guncel ozet icin:

- `CURRENT_BEST.md`

## Veri Politikasi

Ham egitim/test verileri repoya eklenmez. Repo yalnizca kod, model artefaktlari, schema, manifest, metrik, preprocessing aciklamasi ve deney notlarini tutar.

## Arsiv

Tunahan ile uretilen genis deney arsivi `90_Archive/tunahan_full_archive/` altinda tutulur. Kullanilabilir finalistler ayrica ilgili model ailesi klasorlerinin altina cikarilmistir.
