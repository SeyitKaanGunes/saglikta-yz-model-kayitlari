# Balanced metric optimization objective - 03.06.2026

## Hedef

Yeni deneylerde ana hedef, F1 skorunu cok kucuk artirmak icin diger metrikleri bozmak degildir. Hedef, Patojenik F1'i guvenli aralikta korurken MCC, balanced accuracy, specificity ve FP/FN dengesini birlikte iyilestirmektir.

## Referans Adaylar

Mevcut ana referans:

- Recall-safe default: `ensemble/alperen_03.06.2026-21.35`
- PAH FN-guarded decision run: `ensemble/alperen_04.06.2026-16.01_pah_fn_guarded`
- PAH specificity-heavy alternative: `ensemble/alperen_03.06.2026-22.45`
- Probability/blend source: `ensemble/alperen_03.06.2026-20.40`
- Onceki referans: `ensemble/seyitkaangunes_28.05.2026-18.33` / `best_mcc_threshold`

Referans metrikleri:

| Metrik | Deger |
|---|---:|
| Macro F1 | 0.929138 |
| Pooled F1 | 0.906933 |
| Macro MCC | 0.656257 |
| Pooled MCC | 0.599809 |
| Macro balanced accuracy | 0.787805 |
| Pooled balanced accuracy | 0.768197 |
| Macro F1@80 | 0.936695 |
| Macro MCC@80 | 0.649481 |
| TN | 578 |
| FP | 407 |
| FN | 142 |
| TP | 2675 |

`21.35`, yeni egitim degildir. `20.40` olasiliklarini kullanarak 80/20 pozitif prior altinda panel bazli threshold secimi yapar. `04.06.2026-16.01_pah_fn_guarded` kosusunda PAH icin `FN <= 2` default guardrail'iyle daha iyi aday bulunmadigi icin ana default `21.35` olarak kalir. `22.45`, PAH specificity-heavy alternatifidir: PAH F1@80 ve MCC@80 artar, specificity `0.370968 -> 0.419355` olur, ancak FN `1 -> 4` ciktigi icin default degildir. Resmi hesap yalniz pooled positive F1 cikarsa `20.40` score-first yedek adaydir.

## Karar Kurali

Yeni bir aday, ana aday sayilmak icin asagidaki kosullari saglamalidir:

- Macro F1, referansa gore `0.0020`den fazla dusmemeli.
- Pooled F1, referansa gore `0.0020`den fazla dusmemeli.
- Macro MCC veya pooled MCC metriklerinden en az biri artmali.
- Balanced accuracy veya specificity tarafinda net iyilesme olmali.
- FN sayisi referansa gore belirgin artmamali; `+20` ve uzeri FN artisi ana aday icin red sinyalidir.
- FP azalisi, FN patlamasi pahasina geliyorsa aday yalniz analiz alternatifi olarak saklanir.
- PAH default adaylari icin ek kural: `FN <= 2`, `F1@80 >= 21.35`, `MCC@80 > 21.35` ve specificity artisi birlikte saglanmali.
- PAH `FN >= 4` adaylari yalniz specificity-heavy alternatif olarak saklanir; default yapilmaz.

## Izlenecek Metrikler

Her yeni model veya ensemble kaydinda su metrikler birlikte raporlanacak:

- Macro F1
- Pooled F1
- Macro MCC
- Pooled MCC
- Macro balanced accuracy
- Pooled balanced accuracy
- Precision
- Recall
- Specificity
- TN, FP, FN, TP
- Panel bazli F1/MCC/balanced accuracy

## Deney Yonleri

Oncelikli deneyler:

- `18.33` uzerinden panel bazli threshold refinement.
- `alperen_20.40` uzerinden final-fit/prediction paketleme ve daha ileri panel-local refinement.
- F1-korumali MCC objective ile yeni candidate selection.
- MASTER ve PAH icin FP/FN dengesini ayri optimize eden panel-local threshold aramasi.
- PAH icin yeni genis model egitimi acmadan once `21.35` recall-safe default ve `22.45` specificity-heavy alternatif paketleme akisini netlestirmek.
- Missingness-aware meta layer icin daha kucuk ve daha duzenli feature set denemeleri.

Ertelenecek veya red edilecek deneyler:

- Sadece F1'i `0.000x` artirip MCC/balanced accuracy/specificity dusuren adaylar.
- FP'yi sert azaltirken FN'yi belirgin artiran agresif specificity stratejileri.
- Validasyon disi veya fold-disiplini olmayan sentetik veri/genisletme denemeleri.

## Raporlama Notu

PDR ve sonraki karar notlarinda tek bir F1 degeri yerine cok metrikli tablo kullanilacak. Resmi metrik F1 oldugu icin F1 ana guvenlik siniri olarak kalacak; model secimi ise F1-korumali denge hedefiyle yapilacak.
