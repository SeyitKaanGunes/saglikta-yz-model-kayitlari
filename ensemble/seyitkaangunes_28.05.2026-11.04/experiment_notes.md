# Negative-aware threshold search - seyitkaangunes_28.05.2026-11.04

## Amaç
Kaynak OOF blend: `ensemble\seyitkaangunes_28.05.2026-01.08`.

Bu koşu model eğitmez; mevcut blend olasılıkları üzerinde panel bazlı threshold stratejilerini dener. Hedef negatif sınıfı daha iyi yakalamak, yani FP sayısını ve FPR'ı düşürmektir.

## Baseline
| strategy       | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_specificity | macro_recall | macro_precision | fp  | fn  | fp_delta_vs_05 | fn_delta_vs_05 |
| -------------- | ----------------------- | --------- | -------- | ----------------- | ------------ | --------------- | --- | --- | -------------- | -------------- |
| threshold_0.50 | 0.7425                  | 0.5769    | 0.9172   | 0.5244            | 0.9606       | 0.8780          | 453 | 143 | 0              | 0              |

## En İyi Stratejiler
| strategy                       | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_specificity | macro_recall | macro_precision | fp  | fn  | fp_delta_vs_05 | fn_delta_vs_05 |
| ------------------------------ | ----------------------- | --------- | -------- | ----------------- | ------------ | --------------- | --- | --- | -------------- | -------------- |
| best_balanced_accuracy         | 0.7898                  | 0.5416    | 0.8782   | 0.7342            | 0.8454       | 0.9184          | 220 | 542 | -233           | 399            |
| max_mcc_specificity_ge_0.75    | 0.7895                  | 0.5178    | 0.8236   | 0.8243            | 0.7547       | 0.9317          | 205 | 640 | -248           | 497            |
| max_mcc_specificity_ge_0.80    | 0.7871                  | 0.5048    | 0.8161   | 0.8368            | 0.7373       | 0.9350          | 188 | 698 | -265           | 555            |
| max_mcc_specificity_ge_0.65    | 0.7829                  | 0.5248    | 0.8382   | 0.7771            | 0.7886       | 0.9210          | 244 | 554 | -209           | 411            |
| max_mcc_specificity_ge_0.70    | 0.7829                  | 0.5248    | 0.8382   | 0.7771            | 0.7886       | 0.9210          | 244 | 554 | -209           | 411            |
| max_mcc_fp_reduction_ge_20pct  | 0.7812                  | 0.5366    | 0.8873   | 0.6969            | 0.8655       | 0.9106          | 261 | 456 | -192           | 313            |
| max_mcc_specificity_ge_0.60    | 0.7800                  | 0.5276    | 0.8781   | 0.7086            | 0.8515       | 0.9087          | 261 | 476 | -192           | 333            |
| max_mcc_fp_reduction_ge_30pct  | 0.7794                  | 0.5224    | 0.8783   | 0.7133            | 0.8456       | 0.9140          | 255 | 479 | -198           | 336            |
| max_mcc_fp_reduction_ge_40pct  | 0.7765                  | 0.5056    | 0.8624   | 0.7398            | 0.8133       | 0.9192          | 246 | 517 | -207           | 374            |
| best_f0_5                      | 0.7760                  | 0.5605    | 0.8963   | 0.6621            | 0.8898       | 0.9068          | 232 | 509 | -221           | 366            |
| max_specificity_recall_ge_0.90 | 0.7642                  | 0.5381    | 0.9007   | 0.6194            | 0.9090       | 0.8927          | 380 | 267 | -73            | 124            |
| max_mcc_fp_reduction_ge_10pct  | 0.7571                  | 0.5486    | 0.9064   | 0.5892            | 0.9251       | 0.8890          | 403 | 219 | -50            | 76             |
| best_mcc                       | 0.7505                  | 0.5883    | 0.9186   | 0.5422            | 0.9588       | 0.8819          | 439 | 151 | -14            | 8              |
| threshold_0.50                 | 0.7425                  | 0.5769    | 0.9172   | 0.5244            | 0.9606       | 0.8780          | 453 | 143 | 0              | 0              |
| max_specificity_recall_ge_0.95 | 0.7402                  | 0.5625    | 0.9142   | 0.5200            | 0.9604       | 0.8724          | 477 | 133 | 24             | -10            |

## Seçilmiş Panel Detayı
| dataset | strategy                       | threshold | tn  | fp  | fn  | tp   | balanced_accuracy | mcc    | f1     | specificity | recall |
| ------- | ------------------------------ | --------- | --- | --- | --- | ---- | ----------------- | ------ | ------ | ----------- | ------ |
| cftr    | best_balanced_accuracy         | 0.8686    | 18  | 3   | 20  | 70   | 0.8175            | 0.5241 | 0.8589 | 0.8571      | 0.7778 |
| kanser  | best_balanced_accuracy         | 0.5087    | 92  | 28  | 19  | 249  | 0.8479            | 0.7116 | 0.9138 | 0.7667      | 0.9291 |
| master  | best_balanced_accuracy         | 0.6825    | 623 | 159 | 470 | 1679 | 0.7890            | 0.5286 | 0.8422 | 0.7967      | 0.7813 |
| pah     | best_balanced_accuracy         | 0.7271    | 32  | 30  | 33  | 277  | 0.7048            | 0.4021 | 0.8979 | 0.5161      | 0.8935 |
| cftr    | max_mcc_specificity_ge_0.65    | 0.7333    | 15  | 6   | 11  | 79   | 0.7960            | 0.5475 | 0.9029 | 0.7143      | 0.8778 |
| kanser  | max_mcc_specificity_ge_0.65    | 0.5087    | 92  | 28  | 19  | 249  | 0.8479            | 0.7116 | 0.9138 | 0.7667      | 0.9291 |
| master  | max_mcc_specificity_ge_0.65    | 0.6425    | 579 | 203 | 376 | 1773 | 0.7827            | 0.5336 | 0.8596 | 0.7404      | 0.8250 |
| pah     | max_mcc_specificity_ge_0.65    | 0.8906    | 55  | 7   | 148 | 162  | 0.7048            | 0.3066 | 0.6764 | 0.8871      | 0.5226 |
| cftr    | max_mcc_specificity_ge_0.70    | 0.7333    | 15  | 6   | 11  | 79   | 0.7960            | 0.5475 | 0.9029 | 0.7143      | 0.8778 |
| kanser  | max_mcc_specificity_ge_0.70    | 0.5087    | 92  | 28  | 19  | 249  | 0.8479            | 0.7116 | 0.9138 | 0.7667      | 0.9291 |
| master  | max_mcc_specificity_ge_0.70    | 0.6425    | 579 | 203 | 376 | 1773 | 0.7827            | 0.5336 | 0.8596 | 0.7404      | 0.8250 |
| pah     | max_mcc_specificity_ge_0.70    | 0.8906    | 55  | 7   | 148 | 162  | 0.7048            | 0.3066 | 0.6764 | 0.8871      | 0.5226 |
| cftr    | max_specificity_recall_ge_0.90 | 0.6548    | 13  | 8   | 8   | 82   | 0.7651            | 0.5302 | 0.9111 | 0.6190      | 0.9111 |
| kanser  | max_specificity_recall_ge_0.90 | 0.5406    | 93  | 27  | 22  | 246  | 0.8465            | 0.7013 | 0.9094 | 0.7750      | 0.9179 |
| master  | max_specificity_recall_ge_0.90 | 0.5499    | 469 | 313 | 207 | 1942 | 0.7517            | 0.5286 | 0.8819 | 0.5997      | 0.9037 |
| pah     | max_specificity_recall_ge_0.90 | 0.7013    | 30  | 32  | 30  | 280  | 0.6935            | 0.3922 | 0.9003 | 0.4839      | 0.9032 |
| cftr    | threshold_0.50                 | 0.5000    | 10  | 11  | 2   | 88   | 0.7270            | 0.5726 | 0.9312 | 0.4762      | 0.9778 |
| kanser  | threshold_0.50                 | 0.5000    | 91  | 29  | 18  | 250  | 0.8456            | 0.7108 | 0.9141 | 0.7583      | 0.9328 |
| master  | threshold_0.50                 | 0.5000    | 410 | 372 | 119 | 2030 | 0.7345            | 0.5393 | 0.8921 | 0.5243      | 0.9446 |
| pah     | threshold_0.50                 | 0.5000    | 21  | 41  | 4   | 306  | 0.6629            | 0.4850 | 0.9315 | 0.3387      | 0.9871 |

## Dosyalar
- `all_threshold_candidates.csv`: panel bazlı tüm threshold adayları.
- `strategy_panel_metrics.csv`: her stratejinin panel bazlı seçtiği threshold ve metrikler.
- `strategy_macro_summary.csv`: strateji bazlı macro/pooled özet ve baseline farkları.
- `model_params.json`: kaynak run ve strateji bilgisi.

## Not
Bu değerler hidden test değil, OOF/CV tahminleri üzerinde threshold aramasıdır. Threshold'u OOF üzerinde seçmek validasyon performansını iyimser gösterebilir; final karar için özellikle küçük panellerde daha konservatif seçim tercih edilmeli.
