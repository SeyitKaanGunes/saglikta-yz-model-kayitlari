# OOF stacking ensemble - seyitkaangunes_28.05.2026-12.12

## Amaç
Mevcut beş base modelin OOF olasılıklarını meta-feature olarak kullanıp fold-out stacking denemek.

Bu koşuda her veri seti için fold bazında meta-model eğitilir: bir fold tahmin edilirken o fold meta-model eğitiminde kullanılmaz. Böylece doğrudan aynı satır üstünde fit edilen stacking kaçağı azaltılır.

Seçim objective: `best_f1`.

## Kullanılan Featureler
- Base model olasılıkları: `catboost_single_panel, catboost_seed_ensemble, xgboost, extratrees, randomforest`.
- `prob_logit_stats` seçeneğinde olasılıkların logit dönüşümleri ve mean/std/min/max/median özetleri.

## Panel Bazlı Seçilen Meta Modeller
| dataset | config_label                                               | best_f1_threshold | best_f1 | f1_05  | best_mcc | mcc_05 | balanced_accuracy_best_f1_threshold | balanced_accuracy_05 | fp_best_f1_threshold | fn_best_f1_threshold |
| ------- | ---------------------------------------------------------- | ----------------- | ------- | ------ | -------- | ------ | ----------------------------------- | -------------------- | -------------------- | -------------------- |
| cftr    | logreg__prob_logit_stats__balanced__C-0.03_random_state-42 | 0.1638            | 0.9319  | 0.8721 | 0.5711   | 0.4458 | 0.7087                              | 0.7500               | 12                   | 1                    |
| kanser  | logreg__prob__none__C-0.03_random_state-42                 | 0.5161            | 0.9120  | 0.9120 | 0.6992   | 0.6956 | 0.8280                              | 0.8280               | 35                   | 14                   |
| master  | logreg__prob_logit_stats__balanced__C-0.03_random_state-42 | 0.2247            | 0.8945  | 0.8502 | 0.5432   | 0.5214 | 0.7281                              | 0.7800               | 391                  | 94                   |
| pah     | logreg__prob_logit_stats__balanced__C-0.03_random_state-42 | 0.2224            | 0.9255  | 0.8211 | 0.4684   | 0.2726 | 0.6903                              | 0.6677               | 36                   | 12                   |

## Seçilen Stacking Özeti
| threshold_policy   | macro_accuracy | macro_balanced_accuracy | macro_mcc | macro_f1 | macro_precision | macro_recall | macro_specificity | tn  | fp  | fn  | tp   | accuracy | balanced_accuracy | mcc    | f1     | precision | recall | specificity |
| ------------------ | -------------- | ----------------------- | --------- | -------- | --------------- | ------------ | ----------------- | --- | --- | --- | ---- | -------- | ----------------- | ------ | ------ | --------- | ------ | ----------- |
| 05                 | 0.7983         | 0.7564                  | 0.4838    | 0.8638   | 0.8984          | 0.8354       | 0.6775            | 725 | 260 | 523 | 2294 | 0.7941   | 0.7752            | 0.5135 | 0.8542 | 0.8982    | 0.8143 | 0.7360      |
| best_f1_threshold  | 0.8655         | 0.7388                  | 0.5695    | 0.9160   | 0.8731          | 0.9635       | 0.5141            | 511 | 474 | 121 | 2696 | 0.8435   | 0.7379            | 0.5600 | 0.9006 | 0.8505    | 0.9570 | 0.5188      |
| best_mcc_threshold | 0.8655         | 0.7425                  | 0.5705    | 0.9155   | 0.8774          | 0.9577       | 0.5272            | 519 | 466 | 129 | 2688 | 0.8435   | 0.7406            | 0.5606 | 0.9004 | 0.8523    | 0.9542 | 0.5269      |

## Dosyalar
- `config_search_results.csv`: tüm stacking config arama sonuçları.
- `selected_panel_models.csv`: panel bazlı seçilen meta-model configleri.
- `cv_predictions.csv`: cross-fitted OOF stacking tahminleri.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `results_summary.csv`: macro ve pooled metrik özeti.
- `models/`: seçilen panel configleri için fold-level meta-model dosyaları.
- `model_params.json`: kaynak modeller ve arama alanı.

## Not
Stacking config seçimi yine OOF performansına göre yapıldığı için model-selection iyimserliği olabilir. Bu koşuyu final adayı olarak değil, weighted blend üstüne gerçek kazanç var mı diye kontrol deneyi olarak okumak gerekir.
