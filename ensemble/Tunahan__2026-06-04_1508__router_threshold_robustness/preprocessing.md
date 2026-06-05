# Preprocessing

Bu kosuda yeni preprocessing uygulanmadi ve yeni model egitilmedi.

Mevcut deployable panel-router modelleri ve schema'lari aynen korundu:

- MASTER: `hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10`
- PAH: `hidden_random_31_panel_feature_plus_te_official_hardened_all_labeled_d4`
- KANSER: `mcc_pah_recall_safe_friend_d5`
- CFTR: `hidden_anchor_scoremax_balanced_d5_precision_guarded`

Arama yalniz threshold policy uzerinde yapildi.

## Validation Kaynaklari

- MASTER: `official_like_master`
- PAH: `panel_no_overlap`
- KANSER: `panel_no_overlap`
- CFTR: `panel_no_overlap`

Skorlar coklu seed prediction pool uzerinden hesaplandi.

## Threshold Secimi

Grid:

```text
0.05 - 0.95, step 0.005
```

Panel objective:

```text
0.55 * mean_f1 + 0.45 * mean_mcc
```

Guardlar:

- MASTER: mevcut threshold kilitli tutuldu.
- PAH: mean recall `>= 0.90`
- KANSER: mean F1 `>= 0.80`
- CFTR: mean F1 `>= 0.85`

