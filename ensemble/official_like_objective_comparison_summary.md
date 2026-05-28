# Official-like objective comparison

Bu özet, aynı OOF kaynaklarıyla üretilen panel bazlı blend paketlerini karşılaştırır. Skorlar hidden test değil, train üzerindeki OOF/CV tahminlerinden hesaplanmıştır.

| run | folder | seçim hedefi | MCC@0.5 | best MCC | F1@0.5 | best F1 | balanced acc@0.5 | accuracy@0.5 | ROC-AUC | PR-AUC |
| --- | ------ | ------------ | ------- | -------- | ------ | ------- | ---------------- | ------------ | ------- | ------ |
| old_f1_blend | `seyitkaangunes_28.05.2026-01.08` | F1@0.5 | 0.5769 | - | 0.9172 | - | 0.7425 | 0.8683 | 0.8582 | 0.9472 |
| mcc_05 | `seyitkaangunes_28.05.2026-10.22` | MCC@0.5 | 0.5788 | 0.5801 | 0.9169 | 0.9173 | 0.7482 | 0.8683 | 0.8439 | 0.9425 |
| best_mcc | `seyitkaangunes_28.05.2026-10.27` | threshold-optimize MCC | 0.4978 | 0.6063 | 0.9093 | 0.9194 | 0.6955 | 0.8531 | 0.8586 | 0.9476 |
| balanced_accuracy_05 | `seyitkaangunes_28.05.2026-10.31` | balanced acc@0.5 | 0.5620 | 0.5644 | 0.9052 | 0.9131 | 0.7683 | 0.8545 | 0.8437 | 0.9395 |

## Karar

- Submission sabit `0.5` threshold ile sınıflandırılıyorsa ana aday `ensemble/seyitkaangunes_28.05.2026-10.22` olmalı. F1 neredeyse aynı kalırken MCC ve balanced accuracy artıyor.
- Submission/raporlama panel bazlı threshold kullanmaya izin veriyorsa `ensemble/seyitkaangunes_28.05.2026-10.27` ayrıca saklanmalı; macro best MCC `0.6063` ile en yüksek.
- Official değerlendirme balanced accuracy ağırlıklıysa `ensemble/seyitkaangunes_28.05.2026-10.31` güçlü alternatif; fakat F1 ve MCC@0.5 tarafında belirgin bedeli var.
- Eski F1 blend halen en yüksek F1@0.5 ve ROC/PR-AUC tarafında en dengeli paketlerden biri, bu yüzden tamamen silinmemeli.
