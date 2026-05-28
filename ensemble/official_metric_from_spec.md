# Official metric from specification

Kaynak: `2026-_Sağlıkta_Yapay_Zeka_Türkçe_Şartname_v31_wurzz_yenisi.pdf`, bölüm `7.3 Üniversite ve Üzeri Seviyesi Final Değerlendirmesi`.

## Bulgu

Üniversite ve üzeri kategorisi için şartname, modellerin başarısının test verisi üzerindeki tahminlerin gerçek etiketlerle karşılaştırılmasıyla ölçüleceğini ve yarışma sıralamasını belirleyecek temel metriğin TP, FP ve FN üzerinden hesaplanan **F1 Skoru** olacağını söylüyor.

Bu nedenle ana optimizasyon hedefi F1 olmalı. MCC, balanced accuracy, specificity ve confusion matrix raporlanmalı; ancak resmi sıralama metriği olarak görünmüyor.

## Belirsizlik

Şartname üniversite kategorisi için F1'in dört veri setinde nasıl birleştirileceğini açık yazmıyor:

- pooled/micro F1 mi,
- veri seti bazlı macro F1 mi,
- yoksa final sisteminde her veri seti ayrı puanlanıp sonradan mı birleştirilecek.

Lise seviyesi için ayrıca `macro F1-score` ifadesi var, fakat üniversite bölümünde sadece `F1 Skoru` deniyor. Bu yüzden final aday seçerken F1'i hem macro hem pooled biçimde izlemek en güvenli yaklaşım.

## Model Seçimi Etkisi

Resmi skor F1 ise aggressive specificity/negative-aware threshold stratejileri final için riskli. Örneğin FP'yi azaltan balanced accuracy odaklı eşikler FN'yi çok artırıyor ve F1'i düşürüyor.

Şu an en mantıklı final çizgisi:

- F1 odaklı blend: `ensemble/seyitkaangunes_28.05.2026-01.08`
- Karar eşiği alternatifi: `F1 blend + best_mcc` threshold stratejisi, `ensemble/seyitkaangunes_28.05.2026-11.04`

Bu strateji OOF üzerinde macro F1'i `0.9172 -> 0.9186` çıkarırken MCC'yi de `0.5769 -> 0.5883` yükseltiyor ve FP'yi `453 -> 439` indiriyor. Threshold seçimi OOF üstünde yapıldığı için hidden testte aşırı agresif eşikler yerine bu daha konservatif seçenek tercih edilmelidir.
