# Preprocessing

Bu kosuda yeni preprocessing veya yeni model egitimi yoktur.

Kullanilan kaynak:

```text
outputs/master_pah_mcc_beast_run/predictions/combined_validation_prediction_pool.csv
```

Filtre:

```text
dataset == MASTER
split_name == official_like_master
```

Arama:

- Tekil model-id threshold sweep
- Top adaylar uzerinden greedy probability-average ensemble

Threshold grid:

```text
0.30 - 0.95, step 0.005
```

Objective:

```text
0.55 * F1 + 0.45 * MCC
```

Minimum precision filtresi:

```text
precision >= 0.45
```

