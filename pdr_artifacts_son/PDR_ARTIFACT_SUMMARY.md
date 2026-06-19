# PDR Artifact Summary - Son

## Ana Karar

Son PDR model hattı: `ensemble/seyitkaangunes_06.06.2026-15.19_lgbm_allowfn_pdr_tree_blend` içinden **normal F1 veri seti bazlı en iyi** panel seçimleri.

Bu dosya `pdr_artifacts/` içeriğinin kopyası üzerine oluşturuldu ve son ağaç-model blend denemelerinden gelen metrikleri ekler. Eski ana karar ve rapor notları aşağıda korunmuştur.

## Son Model Macro Özeti

- Macro F1: `0.9348`
- Macro F1@80: `0.9418`
- Macro MCC@80: `0.6831`
- Macro specificity: `0.6601`
- Macro Fold Valid F1 Mean: `0.9344`
- Toplam FP/FN: `386/134`
- Train F1 Mean: `NA` (`OOF probability blend`; train-fold tahminleri kaydedilmediği için hesaplanamıyor)

## Önceki Ana Modele Göre Fark

- Macro F1: `0.9333` -> `0.9348` (`+0.0014`)
- Macro F1@80: `0.9403` -> `0.9418` (`+0.0015`)
- Macro MCC@80: `0.6748` -> `0.6831` (`+0.0083`)
- Toplam FP/FN: `393/131` -> `386/134`

## Son Panel Metrikleri

| panel  | model_label                  | threshold | f1       | mcc      | accuracy | fold_valid_f1_mean | fp  | fn  |
| ------ | ---------------------------- | --------- | -------- | -------- | -------- | ------------------ | --- | --- |
| MASTER | PDR selected                 | 0.333513  | 0.902022 | 0.591940 | 0.849539 | 0.902031           | 322 | 119 |
| KANSER | PDR alternative              | 0.391083  | 0.936937 | 0.784873 | 0.909794 | 0.936916           | 27  | 8   |
| PAH    | PDR alternative + ExtraTrees | 0.216470  | 0.944615 | 0.608820 | 0.903226 | 0.944904           | 33  | 3   |
| CFTR   | Weighted Blend + LightGBM    | 0.560961  | 0.955556 | 0.765079 | 0.927928 | 0.953663           | 4   | 4   |

## Son Panel Model İçerikleri

| panel  | model_label                  | candidate                                                                                |
| ------ | ---------------------------- | ---------------------------------------------------------------------------------------- |
| MASTER | PDR selected                 | selected_00_58_fn0                                                                       |
| KANSER | PDR alternative              | alternative_00_02_fn2                                                                    |
| PAH    | PDR alternative + ExtraTrees | alternative_00_02_fn2:0.80+extratrees_28_05:0.20                                         |
| CFTR   | Weighted Blend + LightGBM    | alternative_00_02_fn2:0.60+catboost_panel_native_missing_baseline:0.10+lightgbm_pdr:0.30 |


## 18.06 WeightOpt Skor Artırma Denemesi

Mevcut 9 OOF kaynağı üzerinde SciPy'siz NumPy Dirichlet random/local search ile panel bazlı ağırlık + threshold optimizasyonu yapıldı. Bu adım yeni base model eğitmez; mevcut OOF olasılıklarını daha ince karıştırır.

### WeightOpt Karşılaştırma

| candidate                  | objective    | macro_f1 | delta_macro_f1_vs_son | macro_f1_prior_80 | delta_macro_f1_prior_80_vs_son | macro_mcc_prior_80 | delta_macro_mcc_prior_80_vs_son | pooled_fp | delta_fp_vs_son | pooled_fn | delta_fn_vs_son |
| -------------------------- | ------------ | -------- | --------------------- | ----------------- | ------------------------------ | ------------------ | ------------------------------- | --------- | --------------- | --------- | --------------- |
| pdr_weightopt_f1           | f1           | 0.934933 | 0.000150              | 0.941860          | 0.000108                       | 0.683846           | 0.000764                        | 383       | -3              | 134       | 0               |
| pdr_weightopt_mcc_prior_80 | mcc_prior_80 | 0.934765 | -0.000017             | 0.941865          | 0.000112                       | 0.686964           | 0.003883                        | 381       | -5              | 136       | 2               |
| pdr_weightopt_f1_prior_80  | f1_prior_80  | 0.933848 | -0.000934             | 0.942251          | 0.000498                       | 0.674740           | -0.008342                       | 491       | 105             | 65        | -69             |

### Normal F1 İçin En İyi WeightOpt Panel Seçimi

| panel  | threshold | f1       | f1_prior_80 | mcc_prior_80 | fp  | fn  | compact_weights_json                                                                                  |
| ------ | --------- | -------- | ----------- | ------------ | --- | --- | ----------------------------------------------------------------------------------------------------- |
| MASTER | 0.333571  | 0.902623 | 0.923113    | 0.581621     | 319 | 119 | {"alternative_23_36_specificity_heavy": 0.711579601149393, "selected_00_58_fn0": 0.28840240866155037} |
| KANSER | 0.391198  | 0.936937 | 0.957510    | 0.777711     | 27  | 8   | {"alternative_00_02_fn2": 1.0}                                                                        |
| PAH    | 0.218601  | 0.944615 | 0.932776    | 0.607286     | 33  | 3   | {"alternative_00_02_fn2": 0.8, "extratrees_28_05": 0.2}                                               |
| CFTR   | 0.561062  | 0.955556 | 0.954041    | 0.768764     | 4   | 4   | {"alternative_00_02_fn2": 0.6, "catboost_panel_native_missing_baseline": 0.1, "lightgbm_pdr": 0.3}    |

Ek dosyalar:

- `tables/pdr_weightopt_comparison_vs_son.csv`
- `tables/pdr_weightopt_summary_f1_and_f1prior.csv`
- `tables/pdr_weightopt_panel_metrics_f1_and_f1prior.csv`
- `tables/pdr_weightopt_predictions_f1_and_f1prior.csv`
- `tables/pdr_weightopt_summary_mccprior.csv`
- `tables/pdr_weightopt_panel_metrics_mccprior.csv`
- `tables/pdr_weightopt_predictions_mccprior.csv`
- `model_params/pdr_weightopt_f1_f1prior_model_params.json`
- `model_params/pdr_weightopt_mccprior_model_params.json`


## 18.06 Transform WeightOpt Denemesi

Olasılık ölçeklerini daha iyi karıştırmak için her OOF kaynak için panel-içi rank, logit temperature 0.5 ve logit temperature 2.0 transformları eklendi. Kaynak havuzu 9 kolondan 36 kolona çıktı.

### Tüm WeightOpt Adayları - Son Karşılaştırma

| candidate                            | objective    | macro_f1 | delta_macro_f1_vs_son | macro_f1_prior_80 | delta_macro_f1_prior_80_vs_son | macro_mcc_prior_80 | delta_macro_mcc_prior_80_vs_son | pooled_fp | delta_fp_vs_son | pooled_fn | delta_fn_vs_son |
| ------------------------------------ | ------------ | -------- | --------------------- | ----------------- | ------------------------------ | ------------------ | ------------------------------- | --------- | --------------- | --------- | --------------- |
| transform_pdr_weightopt_f1           | f1           | 0.936217 | 0.001435              | 0.943250          | 0.001498                       | 0.691995           | 0.008913                        | 383       | -3              | 134       | 0               |
| transform_pdr_weightopt_mcc_prior_80 | mcc_prior_80 | 0.936174 | 0.001392              | 0.943288          | 0.001536                       | 0.692474           | 0.009392                        | 382       | -4              | 135       | 1               |
| transform_pdr_weightopt_f1_prior_80  | f1_prior_80  | 0.935592 | 0.000809              | 0.944099          | 0.002347                       | 0.683903           | 0.000821                        | 499       | 113             | 58        | -76             |
| pdr_weightopt_f1                     | f1           | 0.934933 | 0.000150              | 0.941860          | 0.000108                       | 0.683846           | 0.000764                        | 383       | -3              | 134       | 0               |
| pdr_weightopt_mcc_prior_80           | mcc_prior_80 | 0.934765 | -0.000017             | 0.941865          | 0.000112                       | 0.686964           | 0.003883                        | 381       | -5              | 136       | 2               |
| pdr_weightopt_f1_prior_80            | f1_prior_80  | 0.933848 | -0.000934             | 0.942251          | 0.000498                       | 0.674740           | -0.008342                       | 491       | 105             | 65        | -69             |

### Transform Normal F1 En İyi Panel Seçimi

| panel  | threshold | f1       | f1_prior_80 | mcc_prior_80 | fp  | fn  | compact_weights_json                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ------ | --------- | -------- | ----------- | ------------ | --- | --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| MASTER | 0.226563  | 0.902423 | 0.922969    | 0.580603     | 320 | 119 | {"alternative_00_02_fn2__rank": 0.17175533463295084, "alternative_23_36_specificity_heavy": 0.16303755850037116, "alternative_23_36_specificity_heavy__rank": 0.4704408116003535, "selected_00_58_fn0__temp0_5": 0.16890104224081384, "selected_00_58_fn0__temp2_0": 0.0203023743419338}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| KANSER | 0.391198  | 0.936937 | 0.957510    | 0.777711     | 27  | 8   | {"alternative_00_02_fn2": 1.0}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| PAH    | 0.218601  | 0.944615 | 0.932776    | 0.607286     | 33  | 3   | {"alternative_00_02_fn2": 0.8, "extratrees_28_05": 0.2}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| CFTR   | 0.420284  | 0.960894 | 0.959745    | 0.802380     | 3   | 4   | {"alternative_00_02_fn2__temp0_5": 0.1920947325331849, "alternative_00_02_fn2__temp2_0": 0.04312659106431317, "alternative_23_36_specificity_heavy": 0.005802934182510497, "catboost_panel_native_missing_baseline__rank": 0.3293456748729801, "catboost_panel_native_missing_baseline__temp0_5": 0.016575709957928113, "catboost_strong_single_reference__rank": 0.007510920579738135, "catboost_strong_single_reference__temp2_0": 0.018376117432584473, "extratrees_28_05__temp2_0": 0.030511843328882956, "lightgbm_pdr": 0.00825344814624695, "lightgbm_pdr__temp0_5": 0.14187625119523173, "randomforest_28_05": 0.00840238927846105, "selected_00_58_fn0": 0.023233872999534003, "selected_00_58_fn0__rank": 0.08683202490068936, "selected_00_58_fn0__temp0_5": 0.03622537155912238, "xgboost_28_05__temp2_0": 0.032952357983240504} |

Ek transform dosyaları:

- `tables/pdr_son_tree_aligned_probabilities_transformed.csv`
- `tables/pdr_weightopt_transforms_comparison_vs_son.csv`
- `tables/pdr_weightopt_all_comparison_vs_son.csv`
- `tables/pdr_weightopt_transforms_summary_f1_and_f1prior.csv`
- `tables/pdr_weightopt_transforms_panel_metrics_f1_and_f1prior.csv`
- `tables/pdr_weightopt_transforms_predictions_f1_and_f1prior.csv`
- `tables/pdr_weightopt_transforms_summary_mccprior.csv`
- `tables/pdr_weightopt_transforms_panel_metrics_mccprior.csv`
- `tables/pdr_weightopt_transforms_predictions_mccprior.csv`

## 18.06 Deep Transform WeightOpt Denemesi

36 transform OOF kaynağı üzerinde daha derin NumPy Dirichlet random/local search çalıştırıldı (`samples=50000`, panel başına 55037 aday). En iyi dengeli aday `deep_transform_weightopt_mcc_prior_80` oldu.

### Deep WeightOpt Karşılaştırma

| candidate                             | objective    | macro_f1 | delta_macro_f1_vs_son | delta_macro_f1_vs_best_previous_transform | macro_f1_prior_80 | macro_mcc_prior_80 | pooled_fp | pooled_fn |
| ------------------------------------- | ------------ | -------- | --------------------- | ----------------------------------------- | ----------------- | ------------------ | --------- | --------- |
| deep_transform_weightopt_mcc_prior_80 | mcc_prior_80 | 0.936631 | 0.001849              | 0.000414                                  | 0.943730          | 0.695429           | 381       | 134       |
| deep_transform_weightopt_f1           | f1           | 0.936481 | 0.001699              | 0.000264                                  | 0.943319          | 0.688498           | 384       | 132       |
| deep_transform_weightopt_f1_prior_80  | f1_prior_80  | 0.935655 | 0.000873              | -0.000562                                 | 0.944096          | 0.684160           | 494       | 61        |

Öne çıkan sonuç: macro F1 `0.936631`, F1@80 `0.943730`, MCC@80 `0.695429`, pooled FP/FN `381/134`.

### Deep WeightOpt Panel İçeriği

| panel  | threshold | f1       | mcc      | accuracy | f1_prior_80 | mcc_prior_80 | fp  | fn  | compact_weights_json                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ------ | --------- | -------- | -------- | -------- | ----------- | ------------ | --- | --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| MASTER | 0.226566  | 0.902623 | 0.595042 | 0.850563 | 0.923113    | 0.581621     | 319 | 119 | {"alternative_00_02_fn2__rank": 0.07362004442339809, "alternative_23_36_specificity_heavy": 0.16248054764758302, "alternative_23_36_specificity_heavy__rank": 0.6086905425961451, "selected_00_58_fn0__temp0_5": 0.13055775676727718, "selected_00_58_fn0__temp2_0": 0.023931400767468122}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| KANSER | 0.391198  | 0.936937 | 0.784873 | 0.909794 | 0.957510    | 0.777711     | 27  | 8   | {"alternative_00_02_fn2": 1.0}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| PAH    | 0.139542  | 0.946071 | 0.621549 | 0.905914 | 0.934551    | 0.620005     | 32  | 3   | {"alternative_00_02_fn2": 0.6563333814655326, "catboost_panel_native_missing_baseline__rank": 0.024790756657906653, "extratrees_28_05__rank": 0.2781580569514737, "extratrees_28_05__temp2_0": 0.035151768243508436}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| CFTR   | 0.420284  | 0.960894 | 0.798461 | 0.936937 | 0.959745    | 0.802380     | 3   | 4   | {"alternative_00_02_fn2__temp0_5": 0.1920947325331849, "alternative_00_02_fn2__temp2_0": 0.04312659106431317, "alternative_23_36_specificity_heavy": 0.005802934182510497, "catboost_panel_native_missing_baseline__rank": 0.3293456748729801, "catboost_panel_native_missing_baseline__temp0_5": 0.016575709957928113, "catboost_strong_single_reference__rank": 0.007510920579738135, "catboost_strong_single_reference__temp2_0": 0.018376117432584473, "extratrees_28_05__temp2_0": 0.030511843328882956, "lightgbm_pdr": 0.00825344814624695, "lightgbm_pdr__temp0_5": 0.14187625119523173, "randomforest_28_05": 0.00840238927846105, "selected_00_58_fn0": 0.023233872999534003, "selected_00_58_fn0__rank": 0.08683202490068936, "selected_00_58_fn0__temp0_5": 0.03622537155912238, "xgboost_28_05__temp2_0": 0.032952357983240504} |

Ek dosyalar:

- `tables/pdr_deep_weightopt_comparison_vs_previous.csv`
- `tables/pdr_deep_weightopt_best_balanced_panel_metrics.csv`
- `tables/pdr_deep_weightopt_model_contents.csv`
- `tables/pdr_deep_weightopt_predictions_mccprior.csv`
- `model_params/pdr_deep_weightopt_transforms_mccprior_model_params.json`
- `figures/pdr_deep_weightopt_model_comparison.png`
- `figures/pdr_deep_weightopt_confusion_matrices.png`
- `figures/pdr_deep_weightopt_pr_curves.png`
- `figures/pdr_deep_weightopt_threshold_sweep.png`

### Fold-Dışı Sağlamlık Kontrolü

Aynı optimizasyon leave-one-fold-out kontrolüyle de ölçüldü: ağırlık ve threshold her seferinde kalan foldlarda seçildi, dışarıdaki foldda değerlendirildi. Bu kontrol final OOF skorunu değil, overfit riskini gösterir.

LOFO macro F1 `0.926427`, F1@80 `0.933592`, MCC@80 `0.648458`, pooled FP/FN `389/141`.

| panel  | f1       | mcc      | f1_prior_80 | mcc_prior_80 | specificity | fp  | fn  |
| ------ | -------- | -------- | ----------- | ------------ | ----------- | --- | --- |
| MASTER | 0.901377 | 0.588965 | 0.922148    | 0.575482     | 0.585678    | 324 | 120 |
| KANSER | 0.933333 | 0.772166 | 0.954604    | 0.762928     | 0.766667    | 28  | 9   |
| PAH    | 0.944444 | 0.609074 | 0.932927    | 0.609201     | 0.483871    | 32  | 4   |
| CFTR   | 0.926554 | 0.640311 | 0.924688    | 0.646221     | 0.761905    | 5   | 8   |

LOFO dosyaları:

- `tables/pdr_deep_weightopt_lofo_summary_macro.csv`
- `tables/pdr_deep_weightopt_lofo_panel_summary.csv`
- `tables/pdr_deep_weightopt_lofo_fold_metrics.csv`
- `tables/pdr_deep_weightopt_lofo_predictions.csv`

### Sabit Ağırlık LOFO Karşılaştırması

Bu kontrol, her adayın final ağırlıklarını sabit tutup sadece threshold'u train foldlarda yeniden seçer. Hidden/test davranışını okumak için ağırlıkları yeniden optimize eden LOFO'ya göre daha doğrudan bir kıyastır.

Normal F1 threshold objective'inde en iyi sabit-ağırlık LOFO adayı `deep_weightopt_f1`: macro F1 `0.934108`, F1@80 `0.940945`, MCC@80 `0.676470`, FP/FN `384/136`.

MCC@80 threshold objective'inde en iyi sabit-ağırlık LOFO adayı `deep_weightopt_f1`: macro F1 `0.933700`, F1@80 `0.940538`, MCC@80 `0.673819`, FP/FN `384/137`.

| threshold_objective | candidate                        | f1       | f1_prior_80 | mcc_prior_80 | specificity | fp  | fn  |
| ------------------- | -------------------------------- | -------- | ----------- | ------------ | ----------- | --- | --- |
| f1                  | deep_weightopt_f1                | 0.934108 | 0.940945    | 0.676470     | 0.649180    | 384 | 136 |
| f1                  | deep_weightopt_f1_prior_80       | 0.933423 | 0.940634    | 0.674300     | 0.646498    | 404 | 136 |
| f1                  | son_normal_f1                    | 0.932376 | 0.939346    | 0.671983     | 0.660125    | 386 | 138 |
| f1                  | deep_weightopt_mcc_prior_80      | 0.930097 | 0.937015    | 0.661649     | 0.653212    | 383 | 139 |
| f1                  | transform_weightopt_f1           | 0.929683 | 0.936536    | 0.658176     | 0.648860    | 385 | 139 |
| f1                  | transform_weightopt_mcc_prior_80 | 0.928913 | 0.935687    | 0.652226     | 0.644828    | 386 | 140 |
| mcc_prior_80        | deep_weightopt_f1                | 0.933700 | 0.940538    | 0.673819     | 0.649180    | 384 | 137 |
| mcc_prior_80        | deep_weightopt_f1_prior_80       | 0.933423 | 0.940634    | 0.674300     | 0.646498    | 404 | 136 |
| mcc_prior_80        | deep_weightopt_mcc_prior_80      | 0.932749 | 0.939847    | 0.679025     | 0.677021    | 381 | 139 |
| mcc_prior_80        | transform_weightopt_mcc_prior_80 | 0.932291 | 0.939404    | 0.676154     | 0.676702    | 382 | 140 |
| mcc_prior_80        | transform_weightopt_f1           | 0.931927 | 0.938960    | 0.672900     | 0.672669    | 383 | 140 |
| mcc_prior_80        | son_normal_f1                    | 0.927493 | 0.934464    | 0.653484     | 0.660125    | 386 | 142 |

Sabit-ağırlık LOFO dosyaları:

- `tables/pdr_fixed_weight_lofo_f1_summary.csv`
- `tables/pdr_fixed_weight_lofo_mcc_summary.csv`
- `tables/pdr_fixed_weight_lofo_f1_panel_summary.csv`
- `tables/pdr_fixed_weight_lofo_mcc_panel_summary.csv`

## Paket Tamamlama Kontrolü

Bu son pakette aşağıdaki öğeler doğrudan klasör içinde yer alır:

- Karşılaştırma sonuçları: `tables/pdr_son_panel_comparison_vs_original.csv`, `tables/pdr_son_macro_comparison_vs_original.csv`, `tables/pdr_son_tree_candidate_scores.csv`
- Son model tahminleri ve metrikleri: `tables/pdr_son_normal_f1_selected_predictions.csv`, `tables/pdr_son_normal_f1_panel_metrics.csv`, `tables/pdr_son_normal_f1_model_comparison_summary.csv`
- Model içerikleri/ağırlıkları: `tables/pdr_son_model_contents.csv`
- Model parametre kopyaları: `model_params/` klasörü ve `tables/pdr_son_source_model_params.csv`
- Son seçime göre grafikler: `figures/pdr_son_model_comparison.png`, `figures/pdr_son_confusion_matrices.png`, `figures/pdr_son_pr_curves.png`, `figures/pdr_son_threshold_sweep.png`
- Rapor hazır son grafikler: `report_ready/figures/05_son_model_comparison.png`, `06_son_confusion_matrices.png`, `07_son_pr_curves.png`, `08_son_threshold_sweep.png`

Not: `Train F1 Mean` son OOF probability blend seçimleri için hesaplanamaz; çünkü train-fold tahminleri kaynak runlarda kaydedilmedi. Bu nedenle ilgili tabloda `not_available_oof_probability_blend` olarak işaretlenmiştir.

## Son Üretilen Ek Dosyalar

- `tables/pdr_son_normal_f1_panel_metrics.csv`
- `tables/pdr_son_normal_f1_selected_predictions.csv`
- `tables/pdr_son_normal_f1_model_comparison_summary.csv`
- `tables/pdr_son_tree_candidate_scores.csv`
- `tables/pdr_son_tree_aligned_probabilities.csv`
- `report_ready/tables/04_report_son_normal_f1_metrics.csv`

---

# PDR Artifact Summary

## Ana Karar

Ana PDR model hattı: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0`.

Bu hat tek genel model olarak değil, dört panel için ayrı operating point kullanan panel bazlı model hattı olarak raporlanmalıdır.

## Ana Model Macro Özeti

- Macro F1: `0.9333`
- Macro F1@80: `0.9403`
- Macro MCC@80: `0.6748`
- Macro specificity: `0.6437`
- Toplam FP/FN: `393/131`

## Panel Metrikleri

| panel   |   threshold |     f1 |    mcc |   precision |   recall |   specificity |   f1_prior_80 |   mcc_prior_80 |   fp |   fn |
|:--------|------------:|-------:|-------:|------------:|---------:|--------------:|--------------:|---------------:|-----:|-----:|
| CFTR    |      0.5214 | 0.9551 | 0.7746 |      0.9659 |   0.9444 |        0.8571 |        0.9539 |         0.7793 |    3 |    5 |
| KANSER  |      0.3910 | 0.9355 | 0.7789 |      0.9000 |   0.9739 |        0.7583 |        0.9575 |         0.7751 |   29 |    7 |
| MASTER  |      0.3335 | 0.9020 | 0.5919 |      0.8631 |   0.9446 |        0.5882 |        0.9227 |         0.5786 |  322 |  119 |
| PAH     |      0.0223 | 0.9408 | 0.5740 |      0.8883 |   1.0000 |        0.3710 |        0.9271 |         0.5662 |   39 |    0 |

PAH için tahmin dosyasında row-level iki eşik değeri vardır (`0` ve `0.0223013612188`). Tablo metrikleri `prior_aware_y_pred` çıktısı üzerinden hesaplanmıştır; raporda bu değer tek evrensel eşik gibi değil, recall-safe operating point olarak anlatılmalıdır.

## Üretilen Ana Dosyalar

- `tables/pdr_data_profile.csv`
- `tables/pdr_missingness_by_prefix.csv`
- `tables/pdr_model_panel_metrics_all_candidates.csv`
- `tables/pdr_model_comparison_summary.csv`
- `tables/pdr_threshold_sweep_selected_model.csv`
- `tables/pdr_confusion_matrix_selected_model.csv`
- `tables/pdr_pr_curve_points_selected_model.csv`
- `tables/pdr_feature_importance_grouped.csv`
- `figures/pdr_confusion_matrices_selected_model.png`
- `figures/pdr_pr_curves_selected_model.png`
- `figures/pdr_threshold_sweep_selected_model.png`
- `figures/pdr_model_comparison.png`
- `figures/pdr_feature_importance.png`
- `figures/pdr_missingness_by_panel.png`

## Rapor Notu

`00.02_fn2` ve `23.36` alternatifleri daha agresif MCC/specificity sinyali verir, ancak FN artırdığı için ana model yapılmamıştır. Tunahan combined router çalıştırılabilir challenger olarak ayrı tutulmuştur; projection ve smoke metrikleri ana OOF karar zeminiyle doğrudan karıştırılmamalıdır.
