# Score Lift Deney Özeti

Bu dosya ana pipeline'ı değiştirmeden yapılan skor yükseltme denemelerini özetler.

## En İyi Aday

- Aday: `regularized_depth5__zero_plus_missing_flags`
- Model: `CatBoost`
- Missing strategy: `zero_plus_missing_flags`
- Objective: `0.8629`
- MASTER tuned F1: `0.9027`
- Panel default mean F1: `0.8231`

Baseline `report_default` objective `0.8487`, MASTER tuned F1 `0.8985`, panel default mean F1 `0.7990`.

## İlk 12 Aday

| Aday | Model | Missing | MASTER tuned F1 | Panel 0.5 mean F1 | Objective |
|---|---|---|---:|---:|---:|
| regularized_depth5__zero_plus_missing_flags | CatBoost | zero_plus_missing_flags | 0.9027 | 0.8231 | 0.8629 |
| fast_depth5__nan_plus_missing_flags | CatBoost | nan_plus_missing_flags | 0.9012 | 0.8202 | 0.8607 |
| longer_depth6__catboost_nan | CatBoost | catboost_nan | 0.9025 | 0.8176 | 0.8600 |
| longer_depth6__report_fill | CatBoost | report_fill | 0.8971 | 0.8186 | 0.8579 |
| report_default__zero_plus_missing_flags | CatBoost | zero_plus_missing_flags | 0.8990 | 0.8129 | 0.8560 |
| report_default__catboost_nan | CatBoost | catboost_nan | 0.9014 | 0.8105 | 0.8559 |
| longer_depth6__nan_plus_missing_flags | CatBoost | nan_plus_missing_flags | 0.9027 | 0.8087 | 0.8557 |
| depth7_slow__nan_plus_missing_flags | CatBoost | nan_plus_missing_flags | 0.9061 | 0.8049 | 0.8555 |
| longer_depth6__catboost_nan__seed_ensemble | CatBoostSeedEnsemble | catboost_nan | 0.9036 | 0.8056 | 0.8546 |
| depth7_slow__zero_plus_missing_flags | CatBoost | zero_plus_missing_flags | 0.8998 | 0.8092 | 0.8545 |
| fast_depth5__catboost_nan | CatBoost | catboost_nan | 0.9013 | 0.8074 | 0.8543 |
| fast_depth5__zero_plus_missing_flags | CatBoost | zero_plus_missing_flags | 0.9003 | 0.8078 | 0.8541 |

## Panel Bazlı En İyi Eşikler

| Aday | Panel | Eşik modu | Eşik | F1 | Precision | Recall |
|---|---|---|---:|---:|---:|---:|
| fast_depth5__nan_plus_missing_flags | KANSER | default_0_5 | 0.500 | 0.7304 | 0.6000 | 0.9333 |
| fast_depth5__nan_plus_missing_flags | PAH | default_0_5 | 0.500 | 0.8158 | 0.7381 | 0.9118 |
| fast_depth5__nan_plus_missing_flags | CFTR | default_0_5 | 0.500 | 0.9143 | 0.8889 | 0.9412 |
| longer_depth6__catboost_nan | KANSER | default_0_5 | 0.500 | 0.7227 | 0.5811 | 0.9556 |
| longer_depth6__catboost_nan | PAH | default_0_5 | 0.500 | 0.8477 | 0.7711 | 0.9412 |
| longer_depth6__catboost_nan | CFTR | master_validation_f1_tuned | 0.240 | 0.8947 | 0.8095 | 1.0000 |
| longer_depth6__report_fill | KANSER | default_0_5 | 0.500 | 0.7368 | 0.6087 | 0.9333 |
| longer_depth6__report_fill | PAH | default_0_5 | 0.500 | 0.8366 | 0.7529 | 0.9412 |
| longer_depth6__report_fill | CFTR | master_validation_f1_tuned | 0.230 | 0.8947 | 0.8095 | 1.0000 |
| regularized_depth5__zero_plus_missing_flags | KANSER | default_0_5 | 0.500 | 0.7368 | 0.6087 | 0.9333 |
| regularized_depth5__zero_plus_missing_flags | PAH | default_0_5 | 0.500 | 0.8182 | 0.7326 | 0.9265 |
| regularized_depth5__zero_plus_missing_flags | CFTR | master_validation_f1_tuned | 0.270 | 0.9189 | 0.8500 | 1.0000 |
| report_default__catboost_nan | KANSER | default_0_5 | 0.500 | 0.7611 | 0.6324 | 0.9556 |
| report_default__catboost_nan | PAH | default_0_5 | 0.500 | 0.8219 | 0.7692 | 0.8824 |
| report_default__catboost_nan | CFTR | master_validation_f1_tuned | 0.270 | 0.9189 | 0.8500 | 1.0000 |
| report_default__zero_plus_missing_flags | KANSER | default_0_5 | 0.500 | 0.7636 | 0.6462 | 0.9333 |
| report_default__zero_plus_missing_flags | PAH | default_0_5 | 0.500 | 0.8267 | 0.7561 | 0.9118 |
| report_default__zero_plus_missing_flags | CFTR | master_validation_f1_tuned | 0.190 | 0.8718 | 0.7727 | 1.0000 |

## Not

Panel no-overlap skorları model seçiminde yardımcı sinyal olarak kullanılmalı. Gen kolonu olmadığı için gerçek gen-bazlı validasyon hâlâ uygulanamıyor.
