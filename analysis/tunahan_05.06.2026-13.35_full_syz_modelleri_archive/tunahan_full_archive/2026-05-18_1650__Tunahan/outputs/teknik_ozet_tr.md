# Teknofest Sağlıkta Yapay Zeka Teknik Özet

## Uygulanan Hat

Bu koşuda ön rapordaki sızıntı kontrollü tabular yaklaşım izlenmiştir. `Variant_ID` ve `Label` model girdisinden çıkarılmış, anonim özellik matrisi üzerinde CatBoost ana model olarak kullanılmıştır. Kategorik eksikler `NA`, sayısal eksikler `0.0`, eksiklik göstergesi gibi davranan binary sayısal kolonlar ise `1.0` ile doldurulmuştur.

## Veri Kalitesi

| Veri seti | Satır | Label 0 | Label 1 | Eksik feature oranı | Duplicate Variant_ID |
|---|---:|---:|---:|---:|---:|
| MASTER | 2931 | 782 | 2149 | 55.26% | 0 |
| KANSER | 388 | 120 | 268 | 57.50% | 0 |
| PAH | 372 | 62 | 310 | 54.61% | 0 |
| CFTR | 111 | 21 | 90 | 30.45% | 0 |

## Ana Benchmark

Gen bilgisi anonim dosyalarda bulunmadığı için ön rapordaki gen-bazlı ayrık doğrulama birebir uygulanamamıştır. Bunun yerine 10 tekrarlı stratified benchmark yapılmış, panel kontrollerinde master ile `Variant_ID` örtüşmesi olmayan satırlar ayrıca raporlanmıştır.

| MASTER mod | F1 ort. | F1 std | PR-AUC ort. | ROC-AUC ort. | Eşik ort. |
|---|---:|---:|---:|---:|---:|
| 0.5 eşik | 0.8751 | 0.0101 | 0.9297 | 0.8582 | 0.500 |
| F1 tuned | 0.8998 | 0.0068 | 0.9297 | 0.8582 | 0.320 |

## Panel Kontrolü

| Panel | Mod | Satır | F1 | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| KANSER | 0.5 eşik | 142 | 0.7500 | 0.8548 | 0.9260 | 0.6269 | 0.9333 |
| KANSER | Recall tuned | 142 | 0.7097 | 0.8548 | 0.9260 | 0.5570 | 0.9778 |
| PAH | 0.5 eşik | 117 | 0.8344 | 0.8282 | 0.8094 | 0.7590 | 0.9265 |
| PAH | Recall tuned | 117 | 0.8072 | 0.8282 | 0.8094 | 0.6837 | 0.9853 |
| CFTR | 0.5 eşik | 34 | 0.8125 | 0.9481 | 0.9481 | 0.8667 | 0.7647 |
| CFTR | Recall tuned | 34 | 0.9189 | 0.9481 | 0.9481 | 0.8500 | 1.0000 |

## Taban Çizgisi

Logistic Regression, aynı MASTER split üzerinde klasik tabular taban çizgisi olarak koşturulmuştur. Bu karşılaştırma CatBoost'un ana model olarak kalmasını destekler.

| Model | Mod | F1 | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5 eşik | 0.8264 | 0.8899 | 0.7989 | 0.8711 | 0.7860 |
| Logistic Regression | F1 tuned | 0.8708 | 0.8899 | 0.7989 | 0.7887 | 0.9721 |

## Açıklanabilirlik

CatBoost SHAP değerleri 1000 örneklemli master alt kümesi üzerinde özetlenmiştir. Grup düzeyinde en yüksek katkı sırası aşağıdadır.

| Grup | Ortalama mutlak SHAP toplamı |
|---|---:|
| AL | 3.3334 |
| EK | 1.0375 |
| AA | 0.3783 |
| CAT | 0.1376 |

En etkili ilk özellikler:

| Özellik | Grup | Ortalama mutlak SHAP |
|---|---|---:|
| EK_7 | EK | 0.4627 |
| AA_1 | AA | 0.2251 |
| AL_327 | AL | 0.1694 |
| AA_2 | AA | 0.1532 |
| EK_2 | EK | 0.1454 |
| EK_4 | EK | 0.1260 |
| EK_6 | EK | 0.0717 |
| AL_319 | AL | 0.0665 |
| AL_16 | AL | 0.0579 |
| EK_8 | EK | 0.0559 |
| EK_9 | EK | 0.0557 |
| AL_11 | AL | 0.0552 |

## Karar Eşiği

Ana raporlama için `0.500` eşiği korunmuştur. Ek olarak `0.335` eşiği yüksek recall senaryosu için dışa aktarılmıştır. Bu eşik MASTER üzerindeki tekrarlı doğrulamalarda F1'i maksimize eden eşiklerin medyanıdır; panel çıktılarında iki karar da yer almaktadır.
