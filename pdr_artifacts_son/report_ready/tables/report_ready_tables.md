# PDR Report-Ready Tables

## 1. Veri Özeti

| panel   |   rows |   benign_0 |   pathogenic_1 |   pathogenic_rate |   overall_missing_rate |   duplicate_variant_id |
|:--------|-------:|-----------:|---------------:|------------------:|-----------------------:|-----------------------:|
| MASTER  |   2931 |        782 |           2149 |            0.7332 |                 0.5526 |                      0 |
| KANSER  |    388 |        120 |            268 |            0.6907 |                 0.575  |                      0 |
| PAH     |    372 |         62 |            310 |            0.8333 |                 0.5461 |                      0 |
| CFTR    |    111 |         21 |             90 |            0.8108 |                 0.3045 |                      0 |

## 2. Seçilen Ana Model Panel Metrikleri

| panel   |   threshold |   threshold_unique_count |     f1 |    mcc |   precision |   recall |   specificity |   f1_prior_80 |   mcc_prior_80 |   fp |   fn |
|:--------|------------:|-------------------------:|-------:|-------:|------------:|---------:|--------------:|--------------:|---------------:|-----:|-----:|
| CFTR    |      0.5214 |                        1 | 0.9551 | 0.7746 |      0.9659 |   0.9444 |        0.8571 |        0.9539 |         0.7793 |    3 |    5 |
| KANSER  |      0.391  |                        1 | 0.9355 | 0.7789 |      0.9    |   0.9739 |        0.7583 |        0.9575 |         0.7751 |   29 |    7 |
| MASTER  |      0.3335 |                        1 | 0.902  | 0.5919 |      0.8631 |   0.9446 |        0.5882 |        0.9227 |         0.5786 |  322 |  119 |
| PAH     |      0.0223 |                        2 | 0.9408 | 0.574  |      0.8883 |   1      |        0.371  |        0.9271 |         0.5662 |   39 |    0 |

PAH için `threshold_unique_count=2` olması, tahmin dosyasında row-level operating point bulunduğunu gösterir; raporda tek evrensel eşik gibi anlatılmamalıdır.

## 3. Model Karşılaştırma Özeti

| model_id                               | role             |     f1 |    mcc |   specificity |   f1_prior_80 |   mcc_prior_80 |   fp |   fn |
|:---------------------------------------|:-----------------|-------:|-------:|--------------:|--------------:|---------------:|-----:|-----:|
| majority_all_pathogenic_baseline       | baseline         | 0.8669 | 0      |        0      |        0.8889 |         0      |  985 |    0 |
| catboost_panel_native_missing_baseline | baseline         | 0.9271 | 0.6288 |        0.5444 |        0.9352 |         0.6271 |  453 |  100 |
| catboost_strong_single_reference       | single_reference | 0.9257 | 0.6395 |        0.6229 |        0.9347 |         0.6374 |  437 |  129 |
| selected_00_58_fn0                     | selected_main    | 0.9333 | 0.6799 |        0.6437 |        0.9403 |         0.6748 |  393 |  131 |
| alternative_00_02_fn2                  | alternative      | 0.9339 | 0.6834 |        0.6596 |        0.9408 |         0.6786 |  389 |  134 |
| alternative_23_36_specificity_heavy    | alternative      | 0.9339 | 0.6848 |        0.6773 |        0.941  |         0.6815 |  380 |  140 |


## 04 - Son Normal F1 Panel Metrikleri

| panel  | model_label                  | threshold | f1       | mcc      | accuracy | fold_valid_f1_mean | fp  | fn  |
| ------ | ---------------------------- | --------- | -------- | -------- | -------- | ------------------ | --- | --- |
| MASTER | PDR selected                 | 0.333513  | 0.902022 | 0.591940 | 0.849539 | 0.902031           | 322 | 119 |
| KANSER | PDR alternative              | 0.391083  | 0.936937 | 0.784873 | 0.909794 | 0.936916           | 27  | 8   |
| PAH    | PDR alternative + ExtraTrees | 0.216470  | 0.944615 | 0.608820 | 0.903226 | 0.944904           | 33  | 3   |
| CFTR   | Weighted Blend + LightGBM    | 0.560961  | 0.955556 | 0.765079 | 0.927928 | 0.953663           | 4   | 4   |
