# Preprocessing - V37 Targeted MASTER UMAP Precision Guard

## Girdi

Bu deney, V33 tarafından üretilen satır bazlı prediction pool dosyasını kullanır:

```text
06_Ensemble/Atakan__2026-05-25_0001__v33_team_pool_selector/metrics/v33_wide_prediction_pool.csv

Beklenen kolonlar:

dataset
split_name
Variant_ID
label
score_integrated
score_robust
score_proxy
score_selector
Ana skor özellikleri

Aşağıdaki skor özellikleri üretilir:

score_mean_3
score_std_3
score_min_3
score_max_3
score_range_3
diff_proxy_integrated
diff_robust_integrated
diff_proxy_robust
Threshold özellikleri

Her tune fold içinde integrated ensemble için split + panel bazlı threshold seçilir. Ardından:

margin_integrated = score_integrated - threshold_base
abs_margin_integrated = abs(margin_integrated)

özellikleri çıkarılır.

UMAP

UMAP yalnızca tune fold üzerinde fit edilir ve lockbox fold transform edilir. Böylece lockbox bilgisi UMAP fit sürecine girmez.

UMAP parametreleri:

n_components = 2
n_neighbors = 30
min_dist = 0.05
metric = euclidean
random_state = 42
Guard hedefi

Guard modeli yalnızca şu alt kümede eğitilir:

split_name = official_like_master
dataset = MASTER
pred_base = 1

Guard hedefi gerçek label değeridir.

Model

Guard modeli:

LogisticRegression
C = 0.35
penalty = l2
solver = lbfgs
max_iter = 3000
Leakage kontrolü
Variant_ID model feature olarak kullanılmaz.
Label sadece guard eğitimi ve metrik hesaplama için kullanılır.
UMAP her fold'da sadece tune fold üzerinde fit edilir.
Lockbox fold yalnızca transform edilir.
Guard threshold tune fold üzerinde seçilir, lockbox'a doğrudan uygulanır.
