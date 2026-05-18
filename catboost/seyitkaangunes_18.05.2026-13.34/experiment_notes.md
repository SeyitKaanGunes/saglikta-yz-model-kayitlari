# CatBoost - seyitkaangunes_18.05.2026-13.34

## Amaç
Bu koşu, resmi eğitim zip dosyasındaki dört CSV için son PSR raporuyla uyumlu CatBoost tabular baseline kaydıdır. Ham yarışma verisi repoya kopyalanmamıştır; kayıt yalnız deney notları, parametreler, model dosyaları ve sonuç çıktılarından oluşur.

Kayıt konumu: `catboost/seyitkaangunes_18.05.2026-13.34/`

## Kullanılan Veri
Kaynak: `EĞİTİM (TRAIN) SETLERİ.zip`

| Veri seti | Satır | Sütun | Label 0 | Label 1 | Eksik oranı |
|---|---:|---:|---:|---:|---:|
| master | 2931 | 353 | 782 | 2149 | 0.5494 |
| cftr | 111 | 353 | 21 | 90 | 0.3028 |
| pah | 372 | 353 | 62 | 310 | 0.5430 |
| kanser | 388 | 353 | 120 | 268 | 0.5717 |

## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı; yalnız izleme ve sızıntı kontrolü için tutuldu.
- `Label` hedef değişken olarak ayrıldı.
- `CAT_*` ve `AA_*` tipindeki kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
- Sayısal `AL_*` ve `EK_*` kolonlarında NaN değerler CatBoost'un doğal eksik değer işleme mekanizmasına bırakıldı.
- Ölçekleme, winsorization veya boyut indirgeme uygulanmadı.
- Ham veri dosyaları deney klasörüne kopyalanmadı.

## Kullanılan Feature Grupları
- `AL_1` - `AL_334`: anonim sayısal varyant profili özellikleri.
- `CAT_1` - `CAT_6`: anonim kategorik/popülasyon ve bölge tipi özellikler.
- `EK_1` - `EK_9`: ek sayısal biyoinformatik skorlar.
- `AA_1`, `AA_2`: amino asit dönüşüm bilgileri.
- Harici veri tabanı etiketi, genomik koordinat veya doğrudan kimlik alanı kullanılmadı.

## Modeli İyileştirmek İçin Yapılan Değişiklikler
- Son PSR kararına uygun şekilde ana model CatBoost seçildi.
- Dengesiz sınıf dağılımı nedeniyle `auto_class_weights=Balanced` kullanıldı.
- Her veri seti için ayrı model eğitildi; master ve panel CSV'leri otomatik birleştirilmedi.
- Varsayılan 0.5 eşiğinin yanında her fold için F1'i maksimize eden karar eşiği raporlandı.
- Feature importance çıktısı fold ortalamasıyla ayrıca kaydedildi.

## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| cftr | 0.9257 ± 0.0214 | 0.9521 ± 0.0202 | 0.8878 ± 0.1102 | 0.9700 ± 0.0330 |
| kanser | 0.9105 ± 0.0298 | 0.9265 ± 0.0273 | 0.9100 ± 0.0570 | 0.9485 ± 0.0382 |
| master | 0.8749 ± 0.0066 | 0.8994 ± 0.0073 | 0.8581 ± 0.0168 | 0.9307 ± 0.0097 |
| pah | 0.9163 ± 0.0250 | 0.9257 ± 0.0209 | 0.7693 ± 0.0919 | 0.9384 ± 0.0274 |

## Dosyalar
- `model_params.json`: model parametreleri, şema ve validasyon politikası.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost model dosyaları.
- `models/*.json`: CatBoost model JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.

## Notlar
Bu sonuçlar yalnız iç validasyon sonucudur. Panel dosyaları master ile kısmen `Variant_ID` örtüşmesi taşıdığı için ileride yapılacak birleşik eğitimlerde split mutlaka `Variant_ID` bazlı tasarlanmalıdır.
