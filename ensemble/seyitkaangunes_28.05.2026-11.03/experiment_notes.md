# Negative-aware threshold search - seyitkaangunes_28.05.2026-11.03

## Amaç
Kaynak OOF blend: `ensemble\seyitkaangunes_28.05.2026-10.22`.

Bu koşu model eğitmez; mevcut blend olasılıkları üzerinde panel bazlı threshold stratejilerini dener. Hedef negatif sınıfı daha iyi yakalamak, yani FP sayısını ve FPR'ı düşürmektir.

## Baseline
| strategy       | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_specificity | macro_recall | macro_precision | fp  | fn  | fp_delta_vs_05 | fn_delta_vs_05 |
| -------------- | ----------------------- | --------- | -------- | ----------------- | ------------ | --------------- | --- | --- | -------------- | -------------- |
| threshold_0.50 | 0.7482                  | 0.5788    | 0.9169   | 0.5405            | 0.9559       | 0.8814          | 450 | 146 | 0              | 0              |

## En İyi Stratejiler
| strategy                       | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_specificity | macro_recall | macro_precision | fp  | fn  | fp_delta_vs_05 | fn_delta_vs_05 |
| ------------------------------ | ----------------------- | --------- | -------- | ----------------- | ------------ | --------------- | --- | --- | -------------- | -------------- |
| best_balanced_accuracy         | 0.7733                  | 0.5102    | 0.8621   | 0.7243            | 0.8223       | 0.9142          | 220 | 551 | -230           | 405            |
| max_mcc_specificity_ge_0.75    | 0.7730                  | 0.4864    | 0.8075   | 0.8145            | 0.7315       | 0.9275          | 205 | 649 | -245           | 503            |
| max_mcc_specificity_ge_0.65    | 0.7717                  | 0.4876    | 0.8111   | 0.8030            | 0.7405       | 0.9243          | 241 | 572 | -209           | 426            |
| max_mcc_specificity_ge_0.70    | 0.7717                  | 0.4876    | 0.8111   | 0.8030            | 0.7405       | 0.9243          | 241 | 572 | -209           | 426            |
| max_mcc_specificity_ge_0.80    | 0.7709                  | 0.4717    | 0.7981   | 0.8333            | 0.7086       | 0.9331          | 185 | 713 | -265           | 567            |
| max_mcc_fp_reduction_ge_20pct  | 0.7700                  | 0.5178    | 0.8840   | 0.6772            | 0.8627       | 0.9068          | 261 | 459 | -189           | 313            |
| max_mcc_specificity_ge_0.60    | 0.7687                  | 0.5091    | 0.8755   | 0.6868            | 0.8506       | 0.9041          | 262 | 477 | -188           | 331            |
| max_mcc_fp_reduction_ge_30pct  | 0.7670                  | 0.4821    | 0.8488   | 0.7412            | 0.7928       | 0.9180          | 251 | 502 | -199           | 356            |
| max_mcc_fp_reduction_ge_40pct  | 0.7650                  | 0.4697    | 0.8381   | 0.7574            | 0.7726       | 0.9191          | 247 | 527 | -203           | 381            |
| best_f0_5                      | 0.7638                  | 0.5686    | 0.9031   | 0.6166            | 0.9111       | 0.8994          | 235 | 502 | -215           | 356            |
| max_specificity_recall_ge_0.90 | 0.7602                  | 0.5530    | 0.9065   | 0.5956            | 0.9247       | 0.8893          | 382 | 260 | -68            | 114            |
| max_mcc_fp_reduction_ge_10pct  | 0.7553                  | 0.5229    | 0.8955   | 0.6115            | 0.8991       | 0.8935          | 397 | 235 | -53            | 89             |
| best_mcc                       | 0.7497                  | 0.5804    | 0.9170   | 0.5443            | 0.9551       | 0.8824          | 438 | 153 | -12            | 7              |
| threshold_0.50                 | 0.7482                  | 0.5788    | 0.9169   | 0.5405            | 0.9559       | 0.8814          | 450 | 146 | 0              | 0              |
| max_specificity_recall_ge_0.95 | 0.7409                  | 0.5577    | 0.9136   | 0.5242            | 0.9577       | 0.8736          | 475 | 134 | 25             | -12            |

## Seçilmiş Panel Detayı
| dataset | strategy                       | threshold | tn  | fp  | fn  | tp   | balanced_accuracy | mcc    | f1     | specificity | recall |
| ------- | ------------------------------ | --------- | --- | --- | --- | ---- | ----------------- | ------ | ------ | ----------- | ------ |
| cftr    | best_balanced_accuracy         | 0.7470    | 17  | 4   | 28  | 62   | 0.7492            | 0.3976 | 0.7949 | 0.8095      | 0.6889 |
| kanser  | best_balanced_accuracy         | 0.5000    | 93  | 27  | 20  | 248  | 0.8502            | 0.7125 | 0.9134 | 0.7750      | 0.9254 |
| master  | best_balanced_accuracy         | 0.6825    | 623 | 159 | 470 | 1679 | 0.7890            | 0.5286 | 0.8422 | 0.7967      | 0.7813 |
| pah     | best_balanced_accuracy         | 0.7271    | 32  | 30  | 33  | 277  | 0.7048            | 0.4021 | 0.8979 | 0.5161      | 0.8935 |
| cftr    | max_mcc_specificity_ge_0.65    | 0.7470    | 17  | 4   | 28  | 62   | 0.7492            | 0.3976 | 0.7949 | 0.8095      | 0.6889 |
| kanser  | max_mcc_specificity_ge_0.65    | 0.5000    | 93  | 27  | 20  | 248  | 0.8502            | 0.7125 | 0.9134 | 0.7750      | 0.9254 |
| master  | max_mcc_specificity_ge_0.65    | 0.6425    | 579 | 203 | 376 | 1773 | 0.7827            | 0.5336 | 0.8596 | 0.7404      | 0.8250 |
| pah     | max_mcc_specificity_ge_0.65    | 0.8906    | 55  | 7   | 148 | 162  | 0.7048            | 0.3066 | 0.6764 | 0.8871      | 0.5226 |
| cftr    | max_mcc_specificity_ge_0.70    | 0.7470    | 17  | 4   | 28  | 62   | 0.7492            | 0.3976 | 0.7949 | 0.8095      | 0.6889 |
| kanser  | max_mcc_specificity_ge_0.70    | 0.5000    | 93  | 27  | 20  | 248  | 0.8502            | 0.7125 | 0.9134 | 0.7750      | 0.9254 |
| master  | max_mcc_specificity_ge_0.70    | 0.6425    | 579 | 203 | 376 | 1773 | 0.7827            | 0.5336 | 0.8596 | 0.7404      | 0.8250 |
| pah     | max_mcc_specificity_ge_0.70    | 0.8906    | 55  | 7   | 148 | 162  | 0.7048            | 0.3066 | 0.6764 | 0.8871      | 0.5226 |
| cftr    | max_specificity_recall_ge_0.90 | 0.4965    | 11  | 10  | 3   | 87   | 0.7452            | 0.5786 | 0.9305 | 0.5238      | 0.9667 |
| kanser  | max_specificity_recall_ge_0.90 | 0.5000    | 93  | 27  | 20  | 248  | 0.8502            | 0.7125 | 0.9134 | 0.7750      | 0.9254 |
| master  | max_specificity_recall_ge_0.90 | 0.5499    | 469 | 313 | 207 | 1942 | 0.7517            | 0.5286 | 0.8819 | 0.5997      | 0.9037 |
| pah     | max_specificity_recall_ge_0.90 | 0.7013    | 30  | 32  | 30  | 280  | 0.6935            | 0.3922 | 0.9003 | 0.4839      | 0.9032 |
| cftr    | threshold_0.50                 | 0.5000    | 11  | 10  | 3   | 87   | 0.7452            | 0.5786 | 0.9305 | 0.5238      | 0.9667 |
| kanser  | threshold_0.50                 | 0.5000    | 93  | 27  | 20  | 248  | 0.8502            | 0.7125 | 0.9134 | 0.7750      | 0.9254 |
| master  | threshold_0.50                 | 0.5000    | 410 | 372 | 119 | 2030 | 0.7345            | 0.5393 | 0.8921 | 0.5243      | 0.9446 |
| pah     | threshold_0.50                 | 0.5000    | 21  | 41  | 4   | 306  | 0.6629            | 0.4850 | 0.9315 | 0.3387      | 0.9871 |

## Dosyalar
- `all_threshold_candidates.csv`: panel bazlı tüm threshold adayları.
- `strategy_panel_metrics.csv`: her stratejinin panel bazlı seçtiği threshold ve metrikler.
- `strategy_macro_summary.csv`: strateji bazlı macro/pooled özet ve baseline farkları.
- `model_params.json`: kaynak run ve strateji bilgisi.

## Not
Bu değerler hidden test değil, OOF/CV tahminleri üzerinde threshold aramasıdır. Threshold'u OOF üzerinde seçmek validasyon performansını iyimser gösterebilir; final karar için özellikle küçük panellerde daha konservatif seçim tercih edilmeli.
