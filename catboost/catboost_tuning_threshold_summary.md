# CatBoost threshold ve tuning ozeti

Ana omurga: `drop_high_missing_mean_impute`, validation missing policy: `mean_mode`. Karsilastirma referansi `seyitkaangunes_27.05.2026-23.14` yani threshold 0.90 + baseline CatBoost parametreleridir.

## Kisa karar
- Tek global ayar icin hala en dengeli secim: threshold `0.90` + CatBoost `baseline` preset.
- Panel bazli izinliyse F1@0.5 icin CFTR threshold `0.85`, KANSER threshold `0.95`, MASTER `deeper_regularized`, PAH threshold `0.90` baseline secilebilir.
- CatBoost tuning presetleri genel makro skoru gecmedi. `deeper_regularized` sadece MASTER tarafinda anlamli artis verdi.
- `shallow_regularized` ve `conservative` genel olarak ana baselinei dusurdu; `sqrt_balanced` F1@0.5te bazi panelleri artirsa da balanced accuracy ve best-threshold F1 tarafinda zayifladi.

## Makro siralama
| run_folder                      | threshold | catboost_preset     | macro_f1_05 | macro_f1_best | macro_balanced_accuracy | macro_roc_auc | macro_pr_auc |
| ------------------------------- | --------- | ------------------- | ----------- | ------------- | ----------------------- | ------------- | ------------ |
| seyitkaangunes_27.05.2026-23.14 | 0.9000    | baseline            | 0.9071      | 0.9243        | 0.7358                  | 0.8545        | 0.9451       |
| seyitkaangunes_27.05.2026-23.40 | 0.9500    | baseline            | 0.9070      | 0.9253        | 0.7354                  | 0.8549        | 0.9444       |
| seyitkaangunes_27.05.2026-23.46 | 0.9000    | sqrt_balanced       | 0.9066      | 0.9180        | 0.6880                  | 0.8481        | 0.9428       |
| seyitkaangunes_27.05.2026-23.48 | 0.9000    | deeper_regularized  | 0.9044      | 0.9228        | 0.7106                  | 0.8520        | 0.9447       |
| seyitkaangunes_27.05.2026-23.53 | 0.8500    | baseline            | 0.9043      | 0.9188        | 0.7312                  | 0.8428        | 0.9408       |
| seyitkaangunes_27.05.2026-23.50 | 0.9000    | conservative        | 0.9029      | 0.9218        | 0.7259                  | 0.8497        | 0.9426       |
| seyitkaangunes_27.05.2026-23.45 | 0.8000    | baseline            | 0.9019      | 0.9175        | 0.7187                  | 0.8407        | 0.9403       |
| seyitkaangunes_27.05.2026-23.44 | 0.9000    | shallow_regularized | 0.8923      | 0.9179        | 0.7109                  | 0.8433        | 0.9407       |

## Panel bazli F1@0.5 secimi
| dataset | run_folder                      | threshold | catboost_preset    | f1_05_mean | f1_05_mean_delta_vs_base_090 | f1_best_threshold_mean | balanced_accuracy_05_mean | roc_auc_mean | pr_auc_mean |
| ------- | ------------------------------- | --------- | ------------------ | ---------- | ---------------------------- | ---------------------- | ------------------------- | ------------ | ----------- |
| cftr    | seyitkaangunes_27.05.2026-23.53 | 0.8500    | baseline           | 0.9190     | +0.0068                      | 0.9422                 | 0.7178                    | 0.8844       | 0.9706      |
| kanser  | seyitkaangunes_27.05.2026-23.40 | 0.9500    | baseline           | 0.9092     | +0.0005                      | 0.9228                 | 0.8354                    | 0.9120       | 0.9494      |
| master  | seyitkaangunes_27.05.2026-23.48 | 0.9000    | deeper_regularized | 0.8856     | +0.0046                      | 0.8926                 | 0.7293                    | 0.8292       | 0.9165      |
| pah     | seyitkaangunes_27.05.2026-23.14 | 0.9000    | baseline           | 0.9264     | +0.0000                      | 0.9332                 | 0.6647                    | 0.7547       | 0.9320      |

## Her panelde metrik bazli en iyi
| dataset | metric            | score  | threshold | preset             | run_folder                      |
| ------- | ----------------- | ------ | --------- | ------------------ | ------------------------------- |
| cftr    | Balanced accuracy | 0.7178 | 0.8500    | baseline           | seyitkaangunes_27.05.2026-23.53 |
| cftr    | Best-threshold F1 | 0.9562 | 0.9000    | baseline           | seyitkaangunes_27.05.2026-23.14 |
| cftr    | F1@0.5            | 0.9190 | 0.8500    | baseline           | seyitkaangunes_27.05.2026-23.53 |
| cftr    | PR AUC            | 0.9828 | 0.9000    | baseline           | seyitkaangunes_27.05.2026-23.14 |
| cftr    | ROC AUC           | 0.9267 | 0.9000    | baseline           | seyitkaangunes_27.05.2026-23.14 |
| kanser  | Balanced accuracy | 0.8377 | 0.9000    | baseline           | seyitkaangunes_27.05.2026-23.14 |
| kanser  | Best-threshold F1 | 0.9228 | 0.9000    | deeper_regularized | seyitkaangunes_27.05.2026-23.48 |
| kanser  | F1@0.5            | 0.9092 | 0.9500    | baseline           | seyitkaangunes_27.05.2026-23.40 |
| kanser  | PR AUC            | 0.9498 | 0.9000    | deeper_regularized | seyitkaangunes_27.05.2026-23.48 |
| kanser  | ROC AUC           | 0.9124 | 0.9000    | sqrt_balanced      | seyitkaangunes_27.05.2026-23.46 |
| master  | Balanced accuracy | 0.7295 | 0.9500    | baseline           | seyitkaangunes_27.05.2026-23.40 |
| master  | Best-threshold F1 | 0.8926 | 0.9000    | deeper_regularized | seyitkaangunes_27.05.2026-23.48 |
| master  | F1@0.5            | 0.8856 | 0.9000    | deeper_regularized | seyitkaangunes_27.05.2026-23.48 |
| master  | PR AUC            | 0.9177 | 0.9000    | baseline           | seyitkaangunes_27.05.2026-23.14 |
| master  | ROC AUC           | 0.8298 | 0.9000    | baseline           | seyitkaangunes_27.05.2026-23.14 |
| pah     | Balanced accuracy | 0.6647 | 0.9000    | baseline           | seyitkaangunes_27.05.2026-23.14 |
| pah     | Best-threshold F1 | 0.9332 | 0.9000    | baseline           | seyitkaangunes_27.05.2026-23.14 |
| pah     | F1@0.5            | 0.9264 | 0.9000    | baseline           | seyitkaangunes_27.05.2026-23.14 |
| pah     | PR AUC            | 0.9344 | 0.9000    | sqrt_balanced      | seyitkaangunes_27.05.2026-23.46 |
| pah     | ROC AUC           | 0.7671 | 0.9000    | sqrt_balanced      | seyitkaangunes_27.05.2026-23.46 |

## Threshold grid
| dataset | threshold | run_folder                      | f1_05_mean | f1_05_mean_delta_vs_base_090 | f1_best_threshold_mean | balanced_accuracy_05_mean | roc_auc_mean | pr_auc_mean |
| ------- | --------- | ------------------------------- | ---------- | ---------------------------- | ---------------------- | ------------------------- | ------------ | ----------- |
| cftr    | 0.8000    | seyitkaangunes_27.05.2026-23.45 | 0.9095     | -0.0027                      | 0.9371                 | 0.6678                    | 0.8761       | 0.9688      |
| cftr    | 0.8500    | seyitkaangunes_27.05.2026-23.53 | 0.9190     | +0.0068                      | 0.9422                 | 0.7178                    | 0.8844       | 0.9706      |
| cftr    | 0.9000    | seyitkaangunes_27.05.2026-23.14 | 0.9122     | +0.0000                      | 0.9562                 | 0.7122                    | 0.9267       | 0.9828      |
| cftr    | 0.9500    | seyitkaangunes_27.05.2026-23.40 | 0.9122     | +0.0000                      | 0.9562                 | 0.7122                    | 0.9267       | 0.9828      |
| kanser  | 0.8000    | seyitkaangunes_27.05.2026-23.45 | 0.8907     | -0.0180                      | 0.9136                 | 0.8163                    | 0.9047       | 0.9439      |
| kanser  | 0.8500    | seyitkaangunes_27.05.2026-23.53 | 0.8907     | -0.0180                      | 0.9136                 | 0.8163                    | 0.9047       | 0.9439      |
| kanser  | 0.9000    | seyitkaangunes_27.05.2026-23.14 | 0.9087     | +0.0000                      | 0.9203                 | 0.8377                    | 0.9069       | 0.9478      |
| kanser  | 0.9500    | seyitkaangunes_27.05.2026-23.40 | 0.9092     | +0.0005                      | 0.9228                 | 0.8354                    | 0.9120       | 0.9494      |
| master  | 0.8000    | seyitkaangunes_27.05.2026-23.45 | 0.8811     | +0.0001                      | 0.8862                 | 0.7259                    | 0.8274       | 0.9166      |
| master  | 0.8500    | seyitkaangunes_27.05.2026-23.53 | 0.8811     | +0.0001                      | 0.8862                 | 0.7259                    | 0.8274       | 0.9166      |
| master  | 0.9000    | seyitkaangunes_27.05.2026-23.14 | 0.8810     | +0.0000                      | 0.8876                 | 0.7286                    | 0.8298       | 0.9177      |
| master  | 0.9500    | seyitkaangunes_27.05.2026-23.40 | 0.8800     | -0.0010                      | 0.8889                 | 0.7295                    | 0.8261       | 0.9134      |
| pah     | 0.8000    | seyitkaangunes_27.05.2026-23.45 | 0.9264     | +0.0000                      | 0.9332                 | 0.6647                    | 0.7547       | 0.9320      |
| pah     | 0.8500    | seyitkaangunes_27.05.2026-23.53 | 0.9264     | +0.0000                      | 0.9332                 | 0.6647                    | 0.7547       | 0.9320      |
| pah     | 0.9000    | seyitkaangunes_27.05.2026-23.14 | 0.9264     | +0.0000                      | 0.9332                 | 0.6647                    | 0.7547       | 0.9320      |
| pah     | 0.9500    | seyitkaangunes_27.05.2026-23.40 | 0.9264     | +0.0000                      | 0.9332                 | 0.6647                    | 0.7547       | 0.9320      |

## CatBoost preset tuning
| dataset | catboost_preset     | run_folder                      | f1_05_mean | f1_05_mean_delta_vs_base_090 | f1_best_threshold_mean | balanced_accuracy_05_mean | roc_auc_mean | pr_auc_mean |
| ------- | ------------------- | ------------------------------- | ---------- | ---------------------------- | ---------------------- | ------------------------- | ------------ | ----------- |
| cftr    | sqrt_balanced       | seyitkaangunes_27.05.2026-23.46 | 0.9181     | +0.0059                      | 0.9425                 | 0.6394                    | 0.8906       | 0.9730      |
| cftr    | conservative        | seyitkaangunes_27.05.2026-23.50 | 0.9130     | +0.0008                      | 0.9476                 | 0.6928                    | 0.9061       | 0.9775      |
| cftr    | deeper_regularized  | seyitkaangunes_27.05.2026-23.48 | 0.9049     | -0.0073                      | 0.9468                 | 0.6428                    | 0.9089       | 0.9787      |
| cftr    | shallow_regularized | seyitkaangunes_27.05.2026-23.44 | 0.8909     | -0.0213                      | 0.9465                 | 0.6367                    | 0.8950       | 0.9738      |
| kanser  | sqrt_balanced       | seyitkaangunes_27.05.2026-23.46 | 0.9079     | -0.0008                      | 0.9191                 | 0.8243                    | 0.9124       | 0.9492      |
| kanser  | conservative        | seyitkaangunes_27.05.2026-23.50 | 0.9029     | -0.0058                      | 0.9209                 | 0.8274                    | 0.9123       | 0.9476      |
| kanser  | deeper_regularized  | seyitkaangunes_27.05.2026-23.48 | 0.9018     | -0.0069                      | 0.9228                 | 0.8209                    | 0.9110       | 0.9498      |
| kanser  | shallow_regularized | seyitkaangunes_27.05.2026-23.44 | 0.8926     | -0.0161                      | 0.9152                 | 0.8204                    | 0.9044       | 0.9476      |
| master  | deeper_regularized  | seyitkaangunes_27.05.2026-23.48 | 0.8856     | +0.0046                      | 0.8926                 | 0.7293                    | 0.8292       | 0.9165      |
| master  | sqrt_balanced       | seyitkaangunes_27.05.2026-23.46 | 0.8829     | +0.0019                      | 0.8861                 | 0.7003                    | 0.8223       | 0.9145      |
| master  | conservative        | seyitkaangunes_27.05.2026-23.50 | 0.8760     | -0.0050                      | 0.8902                 | 0.7253                    | 0.8248       | 0.9129      |
| master  | shallow_regularized | seyitkaangunes_27.05.2026-23.44 | 0.8729     | -0.0081                      | 0.8848                 | 0.7275                    | 0.8186       | 0.9108      |
| pah     | deeper_regularized  | seyitkaangunes_27.05.2026-23.48 | 0.9252     | -0.0012                      | 0.9289                 | 0.6496                    | 0.7589       | 0.9336      |
| pah     | conservative        | seyitkaangunes_27.05.2026-23.50 | 0.9196     | -0.0067                      | 0.9285                 | 0.6582                    | 0.7557       | 0.9325      |
| pah     | sqrt_balanced       | seyitkaangunes_27.05.2026-23.46 | 0.9173     | -0.0091                      | 0.9244                 | 0.5881                    | 0.7671       | 0.9344      |
| pah     | shallow_regularized | seyitkaangunes_27.05.2026-23.44 | 0.9126     | -0.0138                      | 0.9253                 | 0.6591                    | 0.7553       | 0.9304      |

## Sonraki adim
- Bu noktadan sonra en mantikli deney seed ensemble: ayni secilen pipeline ile 5-10 farkli seed egitip olasilik ortalamasi almak.
- Ayrica OOF tahminlerden panel bazli threshold belirlenmeli; cunku best-threshold F1 ile F1@0.5 arasinda panellere gore fark var.
