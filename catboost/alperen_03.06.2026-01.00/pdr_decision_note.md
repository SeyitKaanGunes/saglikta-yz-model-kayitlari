# PDR Karar Notu - alperen_03.06.2026-01.00

## Kısa Karar

Bu koşu kayda değer bir CatBoost milestone modelidir. Mevcut en iyi `ensemble/seyitkaangunes_28.05.2026-18.33` meta ensemble skorunu geçmez; ancak dört panel için full-train `.cbm` modelleri, preprocessor kayıtları, OOF tahminleri ve PDR uyumlu metrikleri içerdiği için final paketlemeye uygun güçlü bir model tabanı üretir.

Model tipi:

- `CatBoost panel-specific native-missing seed ensemble`
- 4 ayrı panel modeli: `MASTER`, `KANSER`, `PAH`, `CFTR`
- Seeds: `42, 52, 62, 72, 82`
- Validation missing policy: `observed`
- Ana hedef: Patojenik sınıf (`Label=1`) F1

## Neden Bu Deney Seçildi?

Önceki çalışmalar üç teknik dersi net gösterdi:

- Eksik değerler bu veride sinyal taşıyor; bu nedenle numeric NaN değerleri CatBoost native handling ile korundu.
- Panel bazlı preprocessing genel tek preprocessing kararından daha mantıklı.
- Threshold seçimi PDR ve final için ayrı raporlanmalı.

Bu koşuda bu üç karar birlikte uygulandı.

## PDR Uyumlu Özet Metrikler

| Kapsam | Threshold | F1 | MCC | Precision | Recall | Specificity | Balanced Acc | ROC-AUC | PR-AUC | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro panel | `threshold_0.5` | 0.9112 | 0.5787 | 0.8948 | 0.9289 | 0.6084 | 0.7687 | 0.8557 | 0.9449 | 676 | 309 | 325 | 2492 |
| Macro panel | `oof_best_f1_threshold` | 0.9196 | 0.5900 | 0.8776 | 0.9660 | 0.5306 | 0.7483 | 0.8557 | 0.9449 | 527 | 458 | 118 | 2699 |
| Pooled | `threshold_0.5` | 0.8871 | 0.5680 | 0.8897 | 0.8846 | 0.6863 | 0.7855 | 0.8575 | 0.9303 | 676 | 309 | 325 | 2492 |
| Pooled | `oof_best_f1_threshold` | 0.9036 | 0.5757 | 0.8549 | 0.9581 | 0.5350 | 0.7466 | 0.8575 | 0.9303 | 527 | 458 | 118 | 2699 |

## Panel Bazlı F1

| Panel | F1@0.5 | OOF best-threshold F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| CFTR | 0.9355 | 0.9368 | 0.9600 | 0.8693 |
| KANSER | 0.9101 | 0.9153 | 0.9450 | 0.9098 |
| MASTER | 0.8767 | 0.8972 | 0.9321 | 0.8592 |
| PAH | 0.9224 | 0.9290 | 0.9425 | 0.7846 |

## Güçlü Yönler

- Dört panel için ayrı ve paketlenebilir model dosyaları üretildi.
- Missing değerler `0` ile ezilmedi.
- Panel bazlı preprocessing kullanıldı.
- PDR için gerekli F1, MCC, PR-AUC, confusion matrix ve threshold karşılaştırması üretildi.
- `threshold_0.5` daha yüksek specificity verirken, `oof_best_f1_threshold` Patojenik recall ve F1'i artırıyor.

## Sınırlamalar

- Bu sonuçlar hidden test değil, train üzerindeki OOF/CV sonuçlarıdır.
- Current-best meta ensemble (`18.33`) hâlâ daha yüksek macro F1/MCC çizgisindedir.
- `oof_best_f1_threshold` recall artırırken FP sayısını da artırır. PDR'de bu trade-off açık yazılmalıdır.
- Bu model tek başına final adayı değil; sonraki adımda panel-specific blend veya missingness-aware meta layer için güçlü bir base model olarak kullanılmalıdır.

## Sonraki Teknik Adım

Bu koşu yeni CatBoost base model olarak saklanmalı. Sonraki deney, bu modelin OOF tahminlerini mevcut CatBoost/RandomForest/ExtraTrees/XGBoost tahminleriyle blend havuzuna ekleyip panel bazlı F1/MCC kısıtlı seçim yapmalıdır.

## Üretilen Ek PDR Dosyaları

- `pdr_panel_metrics.csv`
- `pdr_macro_pooled_summary.csv`
