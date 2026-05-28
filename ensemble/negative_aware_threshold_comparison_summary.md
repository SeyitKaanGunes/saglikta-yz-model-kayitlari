# Negative-aware threshold comparison

Bu özet, negatif sınıfı daha iyi yakalamak için yapılan threshold denemelerini karşılaştırır. Tüm skorlar hidden test değil, OOF/CV tahminlerinden hesaplanmıştır.

## Kaynak Runlar

| kaynak | klasör | açıklama |
| --- | --- | --- |
| F1 blend threshold search | `seyitkaangunes_28.05.2026-11.04` | `ensemble/seyitkaangunes_28.05.2026-01.08` üstünde threshold taraması |
| MCC blend threshold search | `seyitkaangunes_28.05.2026-11.03` | `ensemble/seyitkaangunes_28.05.2026-10.22` üstünde threshold taraması |
| Balanced blend threshold search | `seyitkaangunes_28.05.2026-11.06` | `ensemble/seyitkaangunes_28.05.2026-10.31` üstünde threshold taraması |

## Kısa Sonuç

- En yüksek balanced accuracy: F1 blend + `best_balanced_accuracy`, macro BA `0.7898`. FP `453 -> 220` düşüyor, fakat FN `143 -> 542` çıkıyor. Bu negatifleri çok daha iyi yakalıyor ama pozitif kaçırma bedeli yüksek.
- En iyi skor-koruyan seçenek: F1 blend + `best_mcc`, macro MCC `0.5883`, F1 `0.9186`. FP sadece `453 -> 439` düşüyor; negatif iyileşmesi küçük ama genel skor en sağlam.
- Daha dengeli negatif-aware aday: Balanced blend + `best_f0_5`, macro BA `0.7723`, MCC `0.5622`, F1 `0.9013`. FP `314 -> 265` düşüyor; FN `362 -> 449` çıkıyor. F1 hala `0.90` üstünde kalırken specificity artıyor.
- Agresif specificity constraint stratejileri CFTR/PAH gibi küçük panellerde recall'u sert düşürdüğü için final aday olarak zayıf.

## Seçilmiş Stratejiler

| kaynak | strateji | macro BA | macro MCC | macro F1 | macro specificity | macro recall | FP | FN | FP delta | FN delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 blend | threshold_0.50 | 0.7425 | 0.5769 | 0.9172 | 0.5244 | 0.9606 | 453 | 143 | 0 | 0 |
| F1 blend | best_mcc | 0.7505 | 0.5883 | 0.9186 | 0.5422 | 0.9588 | 439 | 151 | -14 | +8 |
| F1 blend | best_f0_5 | 0.7760 | 0.5605 | 0.8963 | 0.6621 | 0.8898 | 232 | 509 | -221 | +366 |
| F1 blend | best_balanced_accuracy | 0.7898 | 0.5416 | 0.8782 | 0.7342 | 0.8454 | 220 | 542 | -233 | +399 |
| MCC blend | threshold_0.50 | 0.7482 | 0.5788 | 0.9169 | 0.5405 | 0.9559 | 450 | 146 | 0 | 0 |
| MCC blend | best_mcc | 0.7497 | 0.5804 | 0.9170 | 0.5443 | 0.9551 | 438 | 153 | -12 | +7 |
| MCC blend | best_f0_5 | 0.7638 | 0.5686 | 0.9031 | 0.6166 | 0.9111 | 235 | 502 | -215 | +356 |
| Balanced blend | threshold_0.50 | 0.7683 | 0.5620 | 0.9052 | 0.6211 | 0.9156 | 314 | 362 | 0 | 0 |
| Balanced blend | best_f0_5 | 0.7723 | 0.5622 | 0.9013 | 0.6404 | 0.9041 | 265 | 449 | -49 | +87 |
| Balanced blend | best_balanced_accuracy | 0.7765 | 0.4945 | 0.8348 | 0.7804 | 0.7726 | 242 | 551 | -72 | +189 |

## Karar

Resmi metrik F1 veya MCC ağırlıklıysa final çizgi olarak `F1 blend + best_mcc` daha mantıklı: genel skor artıyor ve FP az da olsa düşüyor.

Negatif sınıfı yakalama özellikle kritikse iki alternatif saklanmalı:

- Orta agresif: `Balanced blend + best_f0_5`. F1 `0.9013` kalıyor, FP `265`e düşüyor.
- Agresif: `F1 blend + best_balanced_accuracy`. FP `220`ye kadar düşüyor ama FN `542`ye çıkıyor; yalnızca balanced accuracy/specificity çok önemliyse kullanılmalı.

Final submission için sırf specificity'yi yükseltmek adına `best_balanced_accuracy` seçmek riskli; çünkü pozitif sınıf kaçırma sayısı çok artıyor.
