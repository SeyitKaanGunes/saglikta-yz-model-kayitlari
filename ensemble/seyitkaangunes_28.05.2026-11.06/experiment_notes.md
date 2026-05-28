# Negative-aware threshold search - seyitkaangunes_28.05.2026-11.06

## Amaç
Kaynak OOF blend: `ensemble\seyitkaangunes_28.05.2026-10.31`.

Bu koşu model eğitmez; mevcut blend olasılıkları üzerinde panel bazlı threshold stratejilerini dener. Hedef negatif sınıfı daha iyi yakalamak, yani FP sayısını ve FPR'ı düşürmektir.

## Baseline
| strategy       | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_specificity | macro_recall | macro_precision | fp  | fn  | fp_delta_vs_05 | fn_delta_vs_05 |
| -------------- | ----------------------- | --------- | -------- | ----------------- | ------------ | --------------- | --- | --- | -------------- | -------------- |
| threshold_0.50 | 0.7683                  | 0.5620    | 0.9052   | 0.6211            | 0.9156       | 0.8955          | 314 | 362 | 0              | 0              |

## En İyi Stratejiler
| strategy                       | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_specificity | macro_recall | macro_precision | fp  | fn  | fp_delta_vs_05 | fn_delta_vs_05 |
| ------------------------------ | ----------------------- | --------- | -------- | ----------------- | ------------ | --------------- | --- | --- | -------------- | -------------- |
| best_balanced_accuracy         | 0.7765                  | 0.4945    | 0.8348   | 0.7804            | 0.7726       | 0.9200          | 242 | 551 | -72            | 189            |
| max_mcc_specificity_ge_0.75    | 0.7763                  | 0.4933    | 0.8338   | 0.7823            | 0.7703       | 0.9204          | 236 | 571 | -78            | 209            |
| max_mcc_specificity_ge_0.70    | 0.7753                  | 0.4959    | 0.8452   | 0.7603            | 0.7903       | 0.9165          | 247 | 529 | -67            | 167            |
| best_f0_5                      | 0.7723                  | 0.5622    | 0.9013   | 0.6404            | 0.9041       | 0.9002          | 265 | 449 | -49            | 87             |
| max_mcc_fp_reduction_ge_20pct  | 0.7718                  | 0.5018    | 0.8670   | 0.7158            | 0.8278       | 0.9114          | 245 | 528 | -69            | 166            |
| max_mcc_specificity_ge_0.65    | 0.7711                  | 0.4976    | 0.8542   | 0.7306            | 0.8115       | 0.9101          | 305 | 412 | -9             | 50             |
| max_mcc_specificity_ge_0.60    | 0.7709                  | 0.5163    | 0.8787   | 0.6830            | 0.8588       | 0.9022          | 309 | 395 | -5             | 33             |
| max_mcc_fp_reduction_ge_40pct  | 0.7699                  | 0.4673    | 0.8228   | 0.7998            | 0.7400       | 0.9281          | 184 | 730 | -130           | 368            |
| max_mcc_fp_reduction_ge_30pct  | 0.7694                  | 0.4717    | 0.8327   | 0.7794            | 0.7593       | 0.9240          | 213 | 629 | -101           | 267            |
| max_mcc_fp_reduction_ge_10pct  | 0.7691                  | 0.5061    | 0.8765   | 0.6909            | 0.8472       | 0.9081          | 253 | 497 | -61            | 135            |
| max_mcc_specificity_ge_0.80    | 0.7690                  | 0.4667    | 0.8074   | 0.8178            | 0.7202       | 0.9290          | 187 | 743 | -127           | 381            |
| threshold_0.50                 | 0.7683                  | 0.5620    | 0.9052   | 0.6211            | 0.9156       | 0.8955          | 314 | 362 | 0              | 0              |
| max_specificity_recall_ge_0.90 | 0.7611                  | 0.5555    | 0.9066   | 0.5966            | 0.9255       | 0.8887          | 402 | 265 | 88             | -97            |
| best_mcc                       | 0.7584                  | 0.5644    | 0.9097   | 0.5866            | 0.9302       | 0.8909          | 329 | 326 | 15             | -36            |
| max_specificity_recall_ge_0.95 | 0.7353                  | 0.5478    | 0.9118   | 0.5130            | 0.9575       | 0.8706          | 510 | 135 | 196            | -227           |

## Seçilmiş Panel Detayı
| dataset | strategy                       | threshold | tn  | fp  | fn  | tp   | balanced_accuracy | mcc    | f1     | specificity | recall |
| ------- | ------------------------------ | --------- | --- | --- | --- | ---- | ----------------- | ------ | ------ | ----------- | ------ |
| cftr    | best_balanced_accuracy         | 0.7470    | 17  | 4   | 28  | 62   | 0.7492            | 0.3976 | 0.7949 | 0.8095      | 0.6889 |
| kanser  | best_balanced_accuracy         | 0.5000    | 93  | 27  | 20  | 248  | 0.8502            | 0.7125 | 0.9134 | 0.7750      | 0.9254 |
| master  | best_balanced_accuracy         | 0.5599    | 584 | 198 | 398 | 1751 | 0.7808            | 0.5262 | 0.8546 | 0.7468      | 0.8148 |
| pah     | best_balanced_accuracy         | 0.7311    | 49  | 13  | 105 | 205  | 0.7258            | 0.3417 | 0.7765 | 0.7903      | 0.6613 |
| cftr    | max_mcc_specificity_ge_0.65    | 0.7470    | 17  | 4   | 28  | 62   | 0.7492            | 0.3976 | 0.7949 | 0.8095      | 0.6889 |
| kanser  | max_mcc_specificity_ge_0.65    | 0.5000    | 93  | 27  | 20  | 248  | 0.8502            | 0.7125 | 0.9134 | 0.7750      | 0.9254 |
| master  | max_mcc_specificity_ge_0.65    | 0.4847    | 529 | 253 | 292 | 1857 | 0.7703            | 0.5325 | 0.8720 | 0.6765      | 0.8641 |
| pah     | max_mcc_specificity_ge_0.65    | 0.6620    | 41  | 21  | 72  | 238  | 0.7145            | 0.3477 | 0.8366 | 0.6613      | 0.7677 |
| cftr    | max_mcc_specificity_ge_0.70    | 0.7470    | 17  | 4   | 28  | 62   | 0.7492            | 0.3976 | 0.7949 | 0.8095      | 0.6889 |
| kanser  | max_mcc_specificity_ge_0.70    | 0.5000    | 93  | 27  | 20  | 248  | 0.8502            | 0.7125 | 0.9134 | 0.7750      | 0.9254 |
| master  | max_mcc_specificity_ge_0.70    | 0.5599    | 584 | 198 | 398 | 1751 | 0.7808            | 0.5262 | 0.8546 | 0.7468      | 0.8148 |
| pah     | max_mcc_specificity_ge_0.70    | 0.6828    | 44  | 18  | 83  | 227  | 0.7210            | 0.3473 | 0.8180 | 0.7097      | 0.7323 |
| cftr    | max_specificity_recall_ge_0.90 | 0.4965    | 11  | 10  | 3   | 87   | 0.7452            | 0.5786 | 0.9305 | 0.5238      | 0.9667 |
| kanser  | max_specificity_recall_ge_0.90 | 0.5000    | 93  | 27  | 20  | 248  | 0.8502            | 0.7125 | 0.9134 | 0.7750      | 0.9254 |
| master  | max_specificity_recall_ge_0.90 | 0.4174    | 447 | 335 | 214 | 1935 | 0.7360            | 0.4995 | 0.8758 | 0.5716      | 0.9004 |
| pah     | max_specificity_recall_ge_0.90 | 0.5202    | 32  | 30  | 28  | 282  | 0.7129            | 0.4315 | 0.9068 | 0.5161      | 0.9097 |
| cftr    | threshold_0.50                 | 0.5000    | 11  | 10  | 3   | 87   | 0.7452            | 0.5786 | 0.9305 | 0.5238      | 0.9667 |
| kanser  | threshold_0.50                 | 0.5000    | 93  | 27  | 20  | 248  | 0.8502            | 0.7125 | 0.9134 | 0.7750      | 0.9254 |
| master  | threshold_0.50                 | 0.5000    | 536 | 246 | 313 | 1836 | 0.7699            | 0.5263 | 0.8679 | 0.6854      | 0.8544 |
| pah     | threshold_0.50                 | 0.5000    | 31  | 31  | 26  | 284  | 0.7081            | 0.4305 | 0.9088 | 0.5000      | 0.9161 |

## Dosyalar
- `all_threshold_candidates.csv`: panel bazlı tüm threshold adayları.
- `strategy_panel_metrics.csv`: her stratejinin panel bazlı seçtiği threshold ve metrikler.
- `strategy_macro_summary.csv`: strateji bazlı macro/pooled özet ve baseline farkları.
- `model_params.json`: kaynak run ve strateji bilgisi.

## Not
Bu değerler hidden test değil, OOF/CV tahminleri üzerinde threshold aramasıdır. Threshold'u OOF üzerinde seçmek validasyon performansını iyimser gösterebilir; final karar için özellikle küçük panellerde daha konservatif seçim tercih edilmeli.
