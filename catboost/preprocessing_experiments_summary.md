# CatBoost preprocessing deneyleri ozeti

Bu dosya, resmi train CSV dosyalarinda ayni CatBoost ayarlariyla kosulan preprocessing varyantlarini tek tabloda toplar. Pozitif delta baseline native CatBoost kosusuna gore iyilesme demektir.

## Arastirma dayanaklari
- CatBoost sayisal eksik degerleri native olarak isleyebiliyor ve missing splitlerini degerlendirebiliyor: https://catboost.ai/docs/en/concepts/algorithm-missing-values-processing
- CatBoost kategorik degiskenleri native categorical feature olarak kullanabiliyor; bu yuzden CAT ve AA alanlari one-hot yapilmadi: https://catboost.ai/docs/en/features/categorical-features
- Mean/median imputation ve missing indicator denemeleri sklearn mantigiyla fold icinde fit edildi; validasyon fold istatistigi train tarafina sizdirilmadi: https://scikit-learn.org/stable/modules/impute.html

## Kisa karar
- Tek bir genel preprocessing secilecekse en dengeli aday `drop_high_missing_row_missing_stats_native`: CFTR ve PAH tarafinda net artirdi, master/kanser tarafinda kayip cok kucuk kaldi.
- Panel bazli secim serbestse master icin `rare_cat_drop_high_missing_row_missing_stats_native`, CFTR icin `drop_high_missing_row_missing_stats_native`, PAH icin F1@0.5 odakli `drop_high_missing_row_missing_stats_native`, kanser icin `drop_high_missing_native` daha mantikli.
- Saf mean/median imputation genel olarak kotu etki verdi. CatBoost native NaN isleme bu veride eksikligin sinyalini daha iyi kullaniyor.

## Baseline skorlar
| dataset | f1_05_mean | f1_best_threshold_mean | balanced_accuracy_05_mean | roc_auc_mean | pr_auc_mean |
| ------- | ---------- | ---------------------- | ------------------------- | ------------ | ----------- |
| cftr    | 0.9257     | 0.9521                 | 0.7233                    | 0.8878       | 0.9700      |
| kanser  | 0.9105     | 0.9265                 | 0.8372                    | 0.9100       | 0.9485      |
| master  | 0.8749     | 0.8994                 | 0.7811                    | 0.8581       | 0.9307      |
| pah     | 0.9163     | 0.9257                 | 0.6630                    | 0.7693       | 0.9384      |

## Panel bazli onerilen varyantlar
| dataset | variant                                             | run_folder                      | f1_05_mean_delta | f1_best_threshold_mean_delta | balanced_accuracy_05_mean_delta | roc_auc_mean_delta | pr_auc_mean_delta |
| ------- | --------------------------------------------------- | ------------------------------- | ---------------- | ---------------------------- | ------------------------------- | ------------------ | ----------------- |
| cftr    | drop_high_missing_row_missing_stats_native          | seyitkaangunes_18.05.2026-14.40 | +0.0054          | +0.0048                      | +0.0250                         | +0.0044            | +0.0019           |
| kanser  | drop_high_missing_native                            | seyitkaangunes_18.05.2026-14.31 | +0.0030          | -0.0018                      | +0.0106                         | -0.0001            | -0.0023           |
| master  | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | +0.0010          | +0.0019                      | +0.0032                         | +0.0017            | +0.0011           |
| pah     | drop_high_missing_row_missing_stats_native          | seyitkaangunes_18.05.2026-14.40 | +0.0062          | +0.0047                      | +0.0186                         | +0.0122            | +0.0040           |

## Her metrikte en iyi varyant
| dataset | metric            | best_variant                                        | run_folder                      | delta   | score  |
| ------- | ----------------- | --------------------------------------------------- | ------------------------------- | ------- | ------ |
| cftr    | Balanced accuracy | drop_high_missing_row_missing_stats_native          | seyitkaangunes_18.05.2026-14.40 | +0.0250 | 0.7483 |
| cftr    | Best-threshold F1 | drop_high_missing_row_missing_stats_native          | seyitkaangunes_18.05.2026-14.40 | +0.0048 | 0.9569 |
| cftr    | F1@0.5            | drop_high_missing_row_missing_stats_native          | seyitkaangunes_18.05.2026-14.40 | +0.0054 | 0.9311 |
| cftr    | PR AUC            | mean_impute_indicators                              | seyitkaangunes_18.05.2026-13.58 | +0.0089 | 0.9789 |
| cftr    | ROC AUC           | mean_impute_indicators                              | seyitkaangunes_18.05.2026-13.58 | +0.0250 | 0.9128 |
| kanser  | Balanced accuracy | drop_high_missing_native                            | seyitkaangunes_18.05.2026-14.31 | +0.0106 | 0.8478 |
| kanser  | Best-threshold F1 | row_missing_stats_native                            | seyitkaangunes_18.05.2026-14.04 | +0.0014 | 0.9279 |
| kanser  | F1@0.5            | drop_high_missing_native                            | seyitkaangunes_18.05.2026-14.31 | +0.0030 | 0.9135 |
| kanser  | PR AUC            | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | +0.0020 | 0.9505 |
| kanser  | ROC AUC           | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | +0.0041 | 0.9141 |
| master  | Balanced accuracy | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | +0.0032 | 0.7843 |
| master  | Best-threshold F1 | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | +0.0019 | 0.9013 |
| master  | F1@0.5            | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | +0.0010 | 0.8760 |
| master  | PR AUC            | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | +0.0011 | 0.9318 |
| master  | ROC AUC           | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | +0.0017 | 0.8598 |
| pah     | Balanced accuracy | drop_high_missing_native                            | seyitkaangunes_18.05.2026-14.31 | +0.0298 | 0.6928 |
| pah     | Best-threshold F1 | rare_cat_row_missing_stats_native                   | seyitkaangunes_18.05.2026-14.22 | +0.0068 | 0.9326 |
| pah     | F1@0.5            | drop_high_missing_row_missing_stats_native          | seyitkaangunes_18.05.2026-14.40 | +0.0062 | 0.9224 |
| pah     | PR AUC            | row_missing_stats_clip_median_indicators            | seyitkaangunes_18.05.2026-14.53 | +0.0112 | 0.9496 |
| pah     | ROC AUC           | row_missing_stats_clip_median_indicators            | seyitkaangunes_18.05.2026-14.53 | +0.0343 | 0.8036 |

## Varyant makro ortalama deltasi
| run_folder                      | variant                                             | macro_f1_05_delta | macro_f1_best_delta | macro_balanced_accuracy_delta | macro_roc_auc_delta | macro_pr_auc_delta |
| ------------------------------- | --------------------------------------------------- | ----------------- | ------------------- | ----------------------------- | ------------------- | ------------------ |
| seyitkaangunes_18.05.2026-14.40 | drop_high_missing_row_missing_stats_native          | +0.0018           | +0.0019             | +0.0104                       | +0.0041             | +0.0005            |
| seyitkaangunes_18.05.2026-14.47 | rare_cat_drop_high_missing_row_missing_stats_native | +0.0004           | -0.0019             | +0.0120                       | +0.0058             | +0.0022            |
| seyitkaangunes_18.05.2026-14.12 | row_missing_stats_median_indicators                 | +0.0000           | -0.0007             | +0.0074                       | +0.0080             | +0.0029            |
| seyitkaangunes_18.05.2026-14.22 | rare_cat_row_missing_stats_native                   | -0.0010           | -0.0001             | +0.0074                       | +0.0030             | +0.0008            |
| seyitkaangunes_18.05.2026-14.53 | row_missing_stats_clip_median_indicators            | -0.0015           | -0.0008             | +0.0054                       | +0.0115             | +0.0031            |
| seyitkaangunes_18.05.2026-14.31 | drop_high_missing_native                            | -0.0016           | -0.0011             | +0.0028                       | +0.0018             | +0.0005            |
| seyitkaangunes_18.05.2026-14.04 | row_missing_stats_native                            | -0.0026           | -0.0004             | +0.0014                       | +0.0107             | +0.0040            |
| seyitkaangunes_18.05.2026-13.58 | mean_impute_indicators                              | -0.0081           | -0.0013             | -0.0117                       | +0.0027             | -0.0013            |
| seyitkaangunes_18.05.2026-13.44 | median_impute                                       | -0.0101           | -0.0092             | -0.0342                       | -0.0235             | -0.0099            |
| seyitkaangunes_18.05.2026-13.48 | mean_impute                                         | -0.0106           | -0.0068             | -0.0296                       | -0.0067             | -0.0038            |
| seyitkaangunes_18.05.2026-13.53 | median_impute_indicators                            | -0.0107           | -0.0041             | -0.0210                       | -0.0001             | -0.0021            |

## Tum panel-varyant F1 deltalari
| dataset | variant                                             | run_folder                      | f1_05_mean_delta | f1_best_threshold_mean_delta | balanced_accuracy_05_mean_delta |
| ------- | --------------------------------------------------- | ------------------------------- | ---------------- | ---------------------------- | ------------------------------- |
| cftr    | drop_high_missing_row_missing_stats_native          | seyitkaangunes_18.05.2026-14.40 | +0.0054          | +0.0048                      | +0.0250                         |
| cftr    | rare_cat_row_missing_stats_native                   | seyitkaangunes_18.05.2026-14.22 | -0.0008          | -0.0049                      | +0.0194                         |
| cftr    | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | -0.0008          | -0.0151                      | +0.0194                         |
| cftr    | row_missing_stats_median_indicators                 | seyitkaangunes_18.05.2026-14.12 | -0.0011          | -0.0045                      | +0.0194                         |
| cftr    | row_missing_stats_clip_median_indicators            | seyitkaangunes_18.05.2026-14.53 | -0.0011          | -0.0045                      | +0.0194                         |
| cftr    | mean_impute_indicators                              | seyitkaangunes_18.05.2026-13.58 | -0.0064          | -0.0027                      | -0.0106                         |
| cftr    | drop_high_missing_native                            | seyitkaangunes_18.05.2026-14.31 | -0.0114          | -0.0066                      | -0.0306                         |
| cftr    | row_missing_stats_native                            | seyitkaangunes_18.05.2026-14.04 | -0.0120          | -0.0054                      | -0.0111                         |
| cftr    | median_impute                                       | seyitkaangunes_18.05.2026-13.44 | -0.0151          | -0.0123                      | -0.0750                         |
| cftr    | median_impute_indicators                            | seyitkaangunes_18.05.2026-13.53 | -0.0169          | -0.0091                      | -0.0361                         |
| cftr    | mean_impute                                         | seyitkaangunes_18.05.2026-13.48 | -0.0201          | -0.0171                      | -0.0756                         |
| kanser  | drop_high_missing_native                            | seyitkaangunes_18.05.2026-14.31 | +0.0030          | -0.0018                      | +0.0106                         |
| kanser  | row_missing_stats_median_indicators                 | seyitkaangunes_18.05.2026-14.12 | -0.0012          | -0.0022                      | +0.0091                         |
| kanser  | drop_high_missing_row_missing_stats_native          | seyitkaangunes_18.05.2026-14.40 | -0.0019          | -0.0019                      | -0.0019                         |
| kanser  | row_missing_stats_native                            | seyitkaangunes_18.05.2026-14.04 | -0.0022          | +0.0014                      | +0.0004                         |
| kanser  | row_missing_stats_clip_median_indicators            | seyitkaangunes_18.05.2026-14.53 | -0.0031          | -0.0028                      | +0.0050                         |
| kanser  | rare_cat_row_missing_stats_native                   | seyitkaangunes_18.05.2026-14.22 | -0.0043          | -0.0019                      | +0.0009                         |
| kanser  | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | -0.0046          | +0.0001                      | +0.0009                         |
| kanser  | median_impute                                       | seyitkaangunes_18.05.2026-13.44 | -0.0101          | -0.0089                      | -0.0071                         |
| kanser  | median_impute_indicators                            | seyitkaangunes_18.05.2026-13.53 | -0.0125          | -0.0022                      | -0.0113                         |
| kanser  | mean_impute_indicators                              | seyitkaangunes_18.05.2026-13.58 | -0.0133          | -0.0028                      | -0.0178                         |
| kanser  | mean_impute                                         | seyitkaangunes_18.05.2026-13.48 | -0.0192          | -0.0107                      | -0.0256                         |
| master  | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | +0.0010          | +0.0019                      | +0.0032                         |
| master  | rare_cat_row_missing_stats_native                   | seyitkaangunes_18.05.2026-14.22 | -0.0000          | -0.0003                      | +0.0023                         |
| master  | row_missing_stats_native                            | seyitkaangunes_18.05.2026-14.04 | -0.0006          | -0.0004                      | -0.0001                         |
| master  | row_missing_stats_clip_median_indicators            | seyitkaangunes_18.05.2026-14.53 | -0.0018          | +0.0003                      | -0.0020                         |
| master  | drop_high_missing_native                            | seyitkaangunes_18.05.2026-14.31 | -0.0020          | -0.0026                      | +0.0014                         |
| master  | row_missing_stats_median_indicators                 | seyitkaangunes_18.05.2026-14.12 | -0.0025          | -0.0003                      | -0.0031                         |
| master  | drop_high_missing_row_missing_stats_native          | seyitkaangunes_18.05.2026-14.40 | -0.0027          | +0.0000                      | -0.0000                         |
| master  | median_impute                                       | seyitkaangunes_18.05.2026-13.44 | -0.0029          | -0.0061                      | -0.0089                         |
| master  | median_impute_indicators                            | seyitkaangunes_18.05.2026-13.53 | -0.0056          | -0.0005                      | -0.0086                         |
| master  | mean_impute                                         | seyitkaangunes_18.05.2026-13.48 | -0.0068          | -0.0035                      | -0.0133                         |
| master  | mean_impute_indicators                              | seyitkaangunes_18.05.2026-13.58 | -0.0076          | -0.0017                      | -0.0057                         |
| pah     | drop_high_missing_row_missing_stats_native          | seyitkaangunes_18.05.2026-14.40 | +0.0062          | +0.0047                      | +0.0186                         |
| pah     | rare_cat_drop_high_missing_row_missing_stats_native | seyitkaangunes_18.05.2026-14.47 | +0.0059          | +0.0057                      | +0.0247                         |
| pah     | row_missing_stats_median_indicators                 | seyitkaangunes_18.05.2026-14.12 | +0.0050          | +0.0043                      | +0.0042                         |
| pah     | row_missing_stats_native                            | seyitkaangunes_18.05.2026-14.04 | +0.0045          | +0.0027                      | +0.0164                         |
| pah     | drop_high_missing_native                            | seyitkaangunes_18.05.2026-14.31 | +0.0041          | +0.0066                      | +0.0298                         |
| pah     | mean_impute                                         | seyitkaangunes_18.05.2026-13.48 | +0.0036          | +0.0042                      | -0.0041                         |
| pah     | rare_cat_row_missing_stats_native                   | seyitkaangunes_18.05.2026-14.22 | +0.0013          | +0.0068                      | +0.0071                         |
| pah     | row_missing_stats_clip_median_indicators            | seyitkaangunes_18.05.2026-14.53 | -0.0001          | +0.0038                      | -0.0006                         |
| pah     | mean_impute_indicators                              | seyitkaangunes_18.05.2026-13.58 | -0.0050          | +0.0020                      | -0.0128                         |
| pah     | median_impute_indicators                            | seyitkaangunes_18.05.2026-13.53 | -0.0078          | -0.0045                      | -0.0282                         |
| pah     | median_impute                                       | seyitkaangunes_18.05.2026-13.44 | -0.0123          | -0.0097                      | -0.0459                         |

## Notlar
- Butun preprocessing adimlari CV fold icinde fit edildi; bu nedenle imputation, rare category ve drop-column kararlarinda validasyon bilgisi kullanilmadi.
- Bu skorlar resmi hidden test degil, train set uzerinde 5-fold stratified CV karsilastirmasidir.
- En iyi resmi strateji icin panel bazli model secimi ve esik optimizasyonu ayrica paketlenmeli.
