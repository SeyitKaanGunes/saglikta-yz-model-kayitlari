# atakanal/saglikta-yz İnceleme Notu

Repo klon konumu: `/Users/ytuna/Desktop/SYZ/external/saglikta-yz`

## Genel Durum

- README boş; asıl bilgi `src/` scriptleri ve `run*_final/models/metadata.json` dosyalarında.
- Bağımlılıklar minimal: pandas, numpy, scikit-learn, catboost.
- Lisans dosyası yok. Bu yüzden kod/modeli doğrudan teslim hattına almak hukuki/etik açıdan dikkat gerektirir.
- Repo içinde üç final CatBoost modeli var:
  - `run2_final/models/catboost_v2_drop90.cbm`
  - `run3_final/models/catboost_v3_sqrtbalanced_drop90.cbm`
  - `run6_final/models/catboost_v6_targetweighted_soft_depth5_drop90.cbm`

## Ana Teknik Çizgi

- Tüm panelleri birleştirip `Panel` kolonunu model feature'ı olarak kullanıyor.
- `Variant_ID` ve `Label` feature listesine alınmıyor.
- `Variant_ID` grup olarak CV splitlerinde kullanılıyor.
- CatBoost ana model ailesi; bazı deneylerde RandomForest, LightGBM/ek blend denemeleri var.
- Resmi test dağılımına benzetmek için panel hedef prevalans ağırlıkları ve panel-specific thresholdlar kullanıyor.

## Preprocessing ve Feature Engineering

- `Panel` kolonu ekleniyor ve kategorik feature olarak kullanılıyor.
- `AA_pair = AA_1 > AA_2` üretiliyor.
- `CAT_34_pair`, `CAT_45_pair`, `CAT_35_pair` gibi CAT kombinasyonları üretiliyor.
- `AL`, `EK`, `CAT`, `AA` aileleri için missing count/rate ekleniyor.
- Numeric aileler için mean, std, min, max, nonzero_count ekleniyor.
- Missing oranı yüzde 90 ve üstü olan kolonlar düşürülüyor.
- Final metadata'ya göre düşürülen kolonlar:
  `AL_1`-`AL_6` ve `AL_27`-`AL_38`.

## Final Model Metadata Özeti

| model | feature_count | cat_count | panel_feature | leakage_feature | önemli ayar |
| --- | ---: | ---: | --- | --- | --- |
| v2 drop90 | 356 | 13 | var | yok | CatBoost baseline/drop90 |
| v3 sqrtbalanced | 356 | 13 | var | yok | depth 4, lr 0.04, SqrtBalanced |
| v6 targetweighted | 356 | 13 | var | yok | depth 5, lr 0.035, l2 14, target prevalence weights |

## Threshold Politikası

v6 final metadata panel thresholdları:

- MASTER: `0.610`
- KANSER: `0.725`
- PAH: `0.555`
- CFTR: `0.545`

Repo ayrıca v9 blend gibi panel-specific ağırlıklı blendler denemiş:

- MASTER: daha çok v6
- KANSER: daha çok v2
- PAH: daha çok RandomForest v8
- CFTR: daha çok v2

Bu fikir bizim mevcut ensemble hattında denenebilir: global ağırlık yerine panel-specific model ağırlığı.

## Leakage Değerlendirmesi

Metadata seviyesinde final modellerde `Variant_ID` ve `Label` feature olarak yok.
`Panel` feature olarak var; test dosyaları panel bazında geliyorsa bu sızıntı değil, bilinen task bağlamı.
Target encoding denemeleri `train_v24_target_encoding_catboost.py` içinde outer validation'a leakage olmayacak şekilde yazılmış; final artifactlerde target encoding mapping görünmüyor.

Riskli veya raporda dikkatli anlatılması gereken yer:

- Prevalence/top-rate policy tarzı yaklaşımlar test dağılımını çok agresif varsayıyor.
- Lisans yok; kod/model doğrudan kullanımı yerine fikirlerini kendi pipeline'ımızda yeniden uygulamak daha doğru.

## Bizim Pipeline İçin Alınabilecek Fikirler

1. `Panel` kolonunu açık feature olarak deneyelim.
2. CAT kombinasyonlarını genişletelim: `CAT_34_pair`, `CAT_45_pair`, `CAT_35_pair`.
3. `AA_missing_count/rate` ve `CAT_missing_rate` ekleyelim.
4. `drop90` feature subset denemesi yapalım; bizim missing-flag stratejimizle karşılaştıralım.
5. Panel-specific ensemble ağırlığı deneyelim.
6. Top-rate / target prevalence policy'yi sadece diagnostic olarak deneyelim; ana rapor modeline dikkatli alalım.

## Smoke Test

`run6_final` modeli bizim MASTER train CSV üzerinde tahmin üretti:

- Çıktı: `/Users/ytuna/Desktop/SYZ/outputs/external_repo_review/atakanal_v6_master_smoke.csv`
- Satır sayısı: `2931` data row + header.
- Threshold: `0.610`
- Tahmin label dağılımı: `{0: 1210, 1: 1721}`

Bu skor kıyası değildir; model muhtemelen aynı public training verisiyle eğitildiği için train üstünde ölçüm anlamlı olmaz. Sadece uyumluluk smoke testidir.
