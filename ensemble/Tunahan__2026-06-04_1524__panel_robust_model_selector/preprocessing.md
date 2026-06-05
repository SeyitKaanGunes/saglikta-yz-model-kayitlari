# Preprocessing

Bu kosuda yeni preprocessing veya yeni model egitimi yoktur.

Kullanilan prediction pool'lar:

- `outputs/master_pah_mcc_beast_run/predictions/combined_validation_prediction_pool.csv`
- `outputs/master_pah_specialist_run/predictions/specialist_prediction_pool.csv`
- `outputs/integrated_tactical_night_run/night_run/predictions/final_prediction_pool.csv`
- `outputs/hidden_test_strategy/night_run/predictions/validation_prediction_pool.csv`

Arama sadece mevcut model skorlarindan panel bazli model-id + threshold secimi yapar.

Threshold grid:

```text
0.05 - 0.95, step 0.005
```

Panel objective:

```text
0.42 * MCC + 0.28 * F1 + 0.12 * precision + 0.10 * specificity + 0.08 * recall
```

Guardrails:

- MASTER: precision `>= 0.55`, MCC `>= 0.50`
- PAH: recall `>= 0.90`, F1 `>= 0.80`
- KANSER: F1 `>= 0.80`
- CFTR: F1 `>= 0.85`

Sadece deploy edilebilir `.cbm` model ve schema artifact'i bulunan adaylar final selector'a alinabilir.

