# Test-like missing validation ozeti

Varsayim: kolon anlamlari testte ayni kalacak, fakat train setindeki missing oranlari testte korunmayabilir veya testte missing hic olmayabilir. Bu nedenle validation foldlari train-fold istatistikleriyle missing siz hale getirilerek ek bir stres testi yapildi.

## Kisa karar
- Native NaN kullanan CatBoost, validation missingleri kapatildiginda MASTER ve KANSER tarafinda cok sert dusuyor. Bu, modelin train missing patternine fazla yaslandigini gosteriyor.
- En guclu genel aday `drop_high_missing_mean_impute`: dort panelde de en yuksek veya esit en yuksek F1@0.5 skorunu verdi.
- Row-missing featurelari testte missing olmayacak varsayiminda riskli gorunuyor; normal CVde iyi gorunen `drop_high_missing_row_missing_stats_native` test-like senaryoda KANSER ve PAH tarafinda bozuldu.
- Clipping, F1@0.5 icin genel adayi gecmedi; sadece KANSER/MASTER balanced accuracy tarafinda kucuk avantaj verdi.

## Panel bazli F1@0.5 secimi
| dataset | variant                       | validation_missing_policy | run_folder                      | f1_05_mean | f1_best_threshold_mean | balanced_accuracy_05_mean | roc_auc_mean | pr_auc_mean |
| ------- | ----------------------------- | ------------------------- | ------------------------------- | ---------- | ---------------------- | ------------------------- | ------------ | ----------- |
| cftr    | drop_high_missing_mean_impute | mean_mode                 | seyitkaangunes_27.05.2026-23.14 | 0.9122     | 0.9562                 | 0.7122                    | 0.9267       | 0.9828      |
| kanser  | drop_high_missing_mean_impute | mean_mode                 | seyitkaangunes_27.05.2026-23.14 | 0.9087     | 0.9203                 | 0.8377                    | 0.9069       | 0.9478      |
| master  | drop_high_missing_mean_impute | mean_mode                 | seyitkaangunes_27.05.2026-23.14 | 0.8810     | 0.8876                 | 0.7286                    | 0.8298       | 0.9177      |
| pah     | drop_high_missing_mean_impute | mean_mode                 | seyitkaangunes_27.05.2026-23.14 | 0.9264     | 0.9332                 | 0.6647                    | 0.7547       | 0.9320      |

## En iyi adaylarin observed native baseline ile farki
| dataset | variant                       | validation_missing_policy | f1_05_mean_delta_vs_observed_native | f1_best_threshold_mean_delta_vs_observed_native | balanced_accuracy_05_mean_delta_vs_observed_native | roc_auc_mean_delta_vs_observed_native | pr_auc_mean_delta_vs_observed_native |
| ------- | ----------------------------- | ------------------------- | ----------------------------------- | ----------------------------------------------- | -------------------------------------------------- | ------------------------------------- | ------------------------------------ |
| cftr    | drop_high_missing_mean_impute | mean_mode                 | -0.0135                             | +0.0040                                         | -0.0111                                            | +0.0389                               | +0.0128                              |
| kanser  | drop_high_missing_mean_impute | mean_mode                 | -0.0018                             | -0.0062                                         | +0.0005                                            | -0.0031                               | -0.0007                              |
| master  | drop_high_missing_mean_impute | mean_mode                 | +0.0061                             | -0.0118                                         | -0.0526                                            | -0.0282                               | -0.0130                              |
| pah     | drop_high_missing_mean_impute | mean_mode                 | +0.0101                             | +0.0075                                         | +0.0017                                            | -0.0146                               | -0.0064                              |

## Makro ortalama siralamasi
| variant                                    | validation_missing_policy | run_folder                      | macro_f1_05 | macro_f1_best | macro_balanced_accuracy | macro_roc_auc | macro_pr_auc | macro_f1_05_delta | macro_f1_best_delta |
| ------------------------------------------ | ------------------------- | ------------------------------- | ----------- | ------------- | ----------------------- | ------------- | ------------ | ----------------- | ------------------- |
| drop_high_missing_mean_impute              | mean_mode                 | seyitkaangunes_27.05.2026-23.14 | 0.9071      | 0.9243        | 0.7358                  | 0.8545        | 0.9451       | +0.4602           | +0.0484             |
| drop_high_missing_clip_mean_impute         | mean_mode                 | seyitkaangunes_27.05.2026-23.23 | 0.9053      | 0.9235        | 0.7347                  | 0.8523        | 0.9430       | +0.4585           | +0.0476             |
| mean_impute                                | mean_mode                 | seyitkaangunes_27.05.2026-23.05 | 0.9002      | 0.9179        | 0.7096                  | 0.8399        | 0.9392       | +0.4534           | +0.0420             |
| drop_high_missing_median_impute            | median_mode               | seyitkaangunes_27.05.2026-22.27 | 0.8945      | 0.9101        | 0.6901                  | 0.8050        | 0.9259       | +0.3707           | +0.0224             |
| median_impute                              | median_mode               | seyitkaangunes_27.05.2026-22.05 | 0.8933      | 0.9126        | 0.6914                  | 0.8091        | 0.9260       | +0.3695           | +0.0248             |
| clip_median_impute                         | median_mode               | seyitkaangunes_27.05.2026-22.16 | 0.8922      | 0.9130        | 0.6847                  | 0.8143        | 0.9294       | +0.3684           | +0.0252             |
| drop_high_missing_clip_median_impute       | median_mode               | seyitkaangunes_27.05.2026-22.38 | 0.8888      | 0.9089        | 0.6830                  | 0.8021        | 0.9253       | +0.3650           | +0.0212             |
| mean_impute                                | median_mode               | seyitkaangunes_27.05.2026-22.57 | 0.5673      | 0.8801        | 0.5445                  | 0.6699        | 0.8561       | +0.0435           | -0.0076             |
| drop_high_missing_row_missing_stats_native | median_mode               | seyitkaangunes_27.05.2026-22.48 | 0.5490      | 0.8879        | 0.5651                  | 0.6803        | 0.8509       | +0.0252           | +0.0002             |

## Her panelde her metrik icin en iyi varyant
| dataset | metric            | variant                            | policy    | run_folder                      | score  |
| ------- | ----------------- | ---------------------------------- | --------- | ------------------------------- | ------ |
| cftr    | Balanced accuracy | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.7122 |
| cftr    | Best-threshold F1 | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.9562 |
| cftr    | F1@0.5            | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.9122 |
| cftr    | PR AUC            | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.9828 |
| cftr    | ROC AUC           | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.9267 |
| kanser  | Balanced accuracy | drop_high_missing_clip_mean_impute | mean_mode | seyitkaangunes_27.05.2026-23.23 | 0.8404 |
| kanser  | Best-threshold F1 | drop_high_missing_clip_mean_impute | mean_mode | seyitkaangunes_27.05.2026-23.23 | 0.9221 |
| kanser  | F1@0.5            | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.9087 |
| kanser  | PR AUC            | mean_impute                        | mean_mode | seyitkaangunes_27.05.2026-23.05 | 0.9513 |
| kanser  | ROC AUC           | drop_high_missing_clip_mean_impute | mean_mode | seyitkaangunes_27.05.2026-23.23 | 0.9140 |
| master  | Balanced accuracy | drop_high_missing_clip_mean_impute | mean_mode | seyitkaangunes_27.05.2026-23.23 | 0.7365 |
| master  | Best-threshold F1 | mean_impute                        | mean_mode | seyitkaangunes_27.05.2026-23.05 | 0.8885 |
| master  | F1@0.5            | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.8810 |
| master  | PR AUC            | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.9177 |
| master  | ROC AUC           | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.8298 |
| pah     | Balanced accuracy | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.6647 |
| pah     | Best-threshold F1 | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.9332 |
| pah     | F1@0.5            | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.9264 |
| pah     | PR AUC            | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.9320 |
| pah     | ROC AUC           | drop_high_missing_mean_impute      | mean_mode | seyitkaangunes_27.05.2026-23.14 | 0.7547 |

## Tum test-like kosular
| dataset | variant                                    | validation_missing_policy | run_folder                      | f1_05_mean | f1_05_mean_delta_vs_policy_native | f1_best_threshold_mean | balanced_accuracy_05_mean | roc_auc_mean | pr_auc_mean |
| ------- | ------------------------------------------ | ------------------------- | ------------------------------- | ---------- | --------------------------------- | ---------------------- | ------------------------- | ------------ | ----------- |
| cftr    | drop_high_missing_mean_impute              | mean_mode                 | seyitkaangunes_27.05.2026-23.14 | 0.9122     | +0.3608                           | 0.9562                 | 0.7122                    | 0.9267       | 0.9828      |
| cftr    | drop_high_missing_clip_mean_impute         | mean_mode                 | seyitkaangunes_27.05.2026-23.23 | 0.9122     | +0.3608                           | 0.9562                 | 0.7122                    | 0.9267       | 0.9828      |
| cftr    | median_impute                              | median_mode               | seyitkaangunes_27.05.2026-22.05 | 0.9106     | +0.0629                           | 0.9404                 | 0.6483                    | 0.8300       | 0.9465      |
| cftr    | clip_median_impute                         | median_mode               | seyitkaangunes_27.05.2026-22.16 | 0.9106     | +0.0629                           | 0.9404                 | 0.6483                    | 0.8300       | 0.9465      |
| cftr    | drop_high_missing_median_impute            | median_mode               | seyitkaangunes_27.05.2026-22.27 | 0.9091     | +0.0614                           | 0.9328                 | 0.6678                    | 0.8111       | 0.9407      |
| cftr    | drop_high_missing_clip_median_impute       | median_mode               | seyitkaangunes_27.05.2026-22.38 | 0.9091     | +0.0614                           | 0.9328                 | 0.6678                    | 0.8111       | 0.9407      |
| cftr    | mean_impute                                | median_mode               | seyitkaangunes_27.05.2026-22.57 | 0.9075     | +0.0598                           | 0.9330                 | 0.6139                    | 0.7478       | 0.9271      |
| cftr    | mean_impute                                | mean_mode                 | seyitkaangunes_27.05.2026-23.05 | 0.9056     | +0.3543                           | 0.9351                 | 0.6478                    | 0.8800       | 0.9704      |
| cftr    | native                                     | median_mode               | seyitkaangunes_27.05.2026-21.55 | 0.8477     | +0.0000                           | 0.9368                 | 0.6711                    | 0.8183       | 0.9472      |
| cftr    | drop_high_missing_row_missing_stats_native | median_mode               | seyitkaangunes_27.05.2026-22.48 | 0.8038     | -0.0439                           | 0.9322                 | 0.6822                    | 0.7911       | 0.9361      |
| cftr    | native                                     | mean_mode                 | seyitkaangunes_27.05.2026-23.32 | 0.5514     | +0.0000                           | 0.9068                 | 0.5683                    | 0.7011       | 0.9074      |
| kanser  | drop_high_missing_mean_impute              | mean_mode                 | seyitkaangunes_27.05.2026-23.14 | 0.9087     | +0.8869                           | 0.9203                 | 0.8377                    | 0.9069       | 0.9478      |
| kanser  | drop_high_missing_clip_mean_impute         | mean_mode                 | seyitkaangunes_27.05.2026-23.23 | 0.9055     | +0.8837                           | 0.9221                 | 0.8404                    | 0.9140       | 0.9494      |
| kanser  | mean_impute                                | mean_mode                 | seyitkaangunes_27.05.2026-23.05 | 0.8931     | +0.8713                           | 0.9166                 | 0.8158                    | 0.9129       | 0.9513      |
| kanser  | drop_high_missing_median_impute            | median_mode               | seyitkaangunes_27.05.2026-22.27 | 0.8905     | +0.8545                           | 0.9054                 | 0.8051                    | 0.8955       | 0.9433      |
| kanser  | median_impute                              | median_mode               | seyitkaangunes_27.05.2026-22.05 | 0.8863     | +0.8503                           | 0.9071                 | 0.8037                    | 0.8924       | 0.9416      |
| kanser  | clip_median_impute                         | median_mode               | seyitkaangunes_27.05.2026-22.16 | 0.8852     | +0.8492                           | 0.9127                 | 0.7950                    | 0.8938       | 0.9439      |
| kanser  | drop_high_missing_clip_median_impute       | median_mode               | seyitkaangunes_27.05.2026-22.38 | 0.8677     | +0.8317                           | 0.9041                 | 0.7798                    | 0.8953       | 0.9473      |
| kanser  | drop_high_missing_row_missing_stats_native | median_mode               | seyitkaangunes_27.05.2026-22.48 | 0.0429     | +0.0069                           | 0.8547                 | 0.4945                    | 0.6215       | 0.7449      |
| kanser  | mean_impute                                | median_mode               | seyitkaangunes_27.05.2026-22.57 | 0.0416     | +0.0056                           | 0.8324                 | 0.4861                    | 0.6348       | 0.7643      |
| kanser  | native                                     | median_mode               | seyitkaangunes_27.05.2026-21.55 | 0.0360     | +0.0000                           | 0.8505                 | 0.5052                    | 0.6443       | 0.7681      |
| kanser  | native                                     | mean_mode                 | seyitkaangunes_27.05.2026-23.32 | 0.0218     | +0.0000                           | 0.8478                 | 0.5014                    | 0.7011       | 0.8062      |
| master  | drop_high_missing_mean_impute              | mean_mode                 | seyitkaangunes_27.05.2026-23.14 | 0.8810     | +0.5760                           | 0.8876                 | 0.7286                    | 0.8298       | 0.9177      |
| master  | drop_high_missing_median_impute            | median_mode               | seyitkaangunes_27.05.2026-22.27 | 0.8794     | +0.5770                           | 0.8847                 | 0.7171                    | 0.7969       | 0.8995      |
| master  | drop_high_missing_clip_mean_impute         | mean_mode                 | seyitkaangunes_27.05.2026-23.23 | 0.8782     | +0.5732                           | 0.8879                 | 0.7365                    | 0.8200       | 0.9113      |
| master  | mean_impute                                | mean_mode                 | seyitkaangunes_27.05.2026-23.05 | 0.8766     | +0.5716                           | 0.8885                 | 0.7314                    | 0.8172       | 0.9074      |
| master  | drop_high_missing_clip_median_impute       | median_mode               | seyitkaangunes_27.05.2026-22.38 | 0.8762     | +0.5738                           | 0.8861                 | 0.7103                    | 0.7958       | 0.8967      |
| master  | clip_median_impute                         | median_mode               | seyitkaangunes_27.05.2026-22.16 | 0.8711     | +0.5687                           | 0.8839                 | 0.7139                    | 0.7988       | 0.8993      |
| master  | median_impute                              | median_mode               | seyitkaangunes_27.05.2026-22.05 | 0.8701     | +0.5677                           | 0.8841                 | 0.7144                    | 0.7936       | 0.8948      |
| master  | drop_high_missing_row_missing_stats_native | median_mode               | seyitkaangunes_27.05.2026-22.48 | 0.4401     | +0.1378                           | 0.8592                 | 0.5836                    | 0.6908       | 0.8421      |
| master  | mean_impute                                | median_mode               | seyitkaangunes_27.05.2026-22.57 | 0.4109     | +0.1086                           | 0.8574                 | 0.5780                    | 0.6779       | 0.8367      |
| master  | native                                     | mean_mode                 | seyitkaangunes_27.05.2026-23.32 | 0.3050     | +0.0000                           | 0.8512                 | 0.5663                    | 0.6619       | 0.8379      |
| master  | native                                     | median_mode               | seyitkaangunes_27.05.2026-21.55 | 0.3024     | +0.0000                           | 0.8576                 | 0.5527                    | 0.6692       | 0.8299      |
| pah     | drop_high_missing_mean_impute              | mean_mode                 | seyitkaangunes_27.05.2026-23.14 | 0.9264     | +0.0173                           | 0.9332                 | 0.6647                    | 0.7547       | 0.9320      |
| pah     | mean_impute                                | mean_mode                 | seyitkaangunes_27.05.2026-23.05 | 0.9255     | +0.0164                           | 0.9315                 | 0.6435                    | 0.7495       | 0.9278      |
| pah     | drop_high_missing_clip_mean_impute         | mean_mode                 | seyitkaangunes_27.05.2026-23.23 | 0.9253     | +0.0161                           | 0.9279                 | 0.6496                    | 0.7485       | 0.9284      |
| pah     | native                                     | median_mode               | seyitkaangunes_27.05.2026-21.55 | 0.9091     | +0.0000                           | 0.9061                 | 0.5000                    | 0.6680       | 0.9069      |
| pah     | drop_high_missing_row_missing_stats_native | median_mode               | seyitkaangunes_27.05.2026-22.48 | 0.9091     | +0.0000                           | 0.9056                 | 0.5000                    | 0.6179       | 0.8805      |
| pah     | mean_impute                                | median_mode               | seyitkaangunes_27.05.2026-22.57 | 0.9091     | +0.0000                           | 0.8976                 | 0.5000                    | 0.6192       | 0.8964      |
| pah     | native                                     | mean_mode                 | seyitkaangunes_27.05.2026-23.32 | 0.9091     | +0.0000                           | 0.8980                 | 0.5000                    | 0.6181       | 0.8864      |
| pah     | median_impute                              | median_mode               | seyitkaangunes_27.05.2026-22.05 | 0.9063     | -0.0028                           | 0.9187                 | 0.5992                    | 0.7206       | 0.9210      |
| pah     | drop_high_missing_clip_median_impute       | median_mode               | seyitkaangunes_27.05.2026-22.38 | 0.9022     | -0.0069                           | 0.9127                 | 0.5742                    | 0.7062       | 0.9166      |
| pah     | clip_median_impute                         | median_mode               | seyitkaangunes_27.05.2026-22.16 | 0.9019     | -0.0072                           | 0.9148                 | 0.5816                    | 0.7347       | 0.9281      |
| pah     | drop_high_missing_median_impute            | median_mode               | seyitkaangunes_27.05.2026-22.27 | 0.8988     | -0.0103                           | 0.9177                 | 0.5703                    | 0.7165       | 0.9203      |

## Notlar
- Bu bir hidden test degil; train set uzerinde testte missing olmayabilir varsayimini simule eden CV stres testidir.
- Mean/mode ve median/mode doldurma, validation fold icin sadece train fold istatistikleriyle yapildi; validation target veya validation dagilim istatistigi kullanilmadi.
- Final submission icin bu sonuca gore missing indicator ve row missing count featurelarini ana modelden cikarmak daha guvenli gorunuyor.
