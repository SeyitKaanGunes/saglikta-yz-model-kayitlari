# PAH benign-aware blend search - alperen_03.06.2026-22.45

## Amaç

Bu koşu CFTR, KANSER ve MASTER tahminlerini kilitli tutar. Yalnız PAH için mevcut olasılığa alternatif model kaynakları kontrollü biçimde karıştırılır. Seçim F1@80 kaybını sınırlarken MCC ve specificity artışı arar.

## Kaynak

- Source run: `ensemble\alperen_03.06.2026-21.35`
- Locked panels: `cftr`, `kanser`, `master`
- Target panel: `pah`

## Seçilen PAH Adayı

- Candidate: `current_21_35:0.95+catboost_catboost_seyitkaangunes_27_05_2026-22_57:0.05`
- Weights: `{"catboost_catboost_seyitkaangunes_27_05_2026-22_57": 0.05, "current_21_35": 0.95}`
- Threshold: `0.071303`

| PAH metric | Baseline | Selected | Delta |
|---|---:|---:|---:|
| f1 | 0.939210 | 0.938650 | -0.000559 |
| mcc | 0.557859 | 0.556304 | -0.001556 |
| precision | 0.887931 | 0.894737 | 0.006806 |
| recall | 0.996774 | 0.987097 | -0.009677 |
| specificity | 0.370968 | 0.419355 | 0.048387 |
| f1_prior_80 | 0.925496 | 0.925870 | 0.000374 |
| mcc_prior_80 | 0.552512 | 0.556597 | 0.004085 |
| fp | 39 | 36 | -3 |
| fn | 1 | 4 | 3 |

## Genel Özet

| Scope | F1 | MCC | Specificity | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.928998 | 0.655868 | 0.621066 | 0.936788 | 0.650502 | 404 | 145 |
| Pooled | 0.906839 | 0.600115 | 0.589848 | 0.924912 | 0.588686 | 404 | 145 |

## Kaynak Run'a Göre Macro Değişim

| F1 delta | MCC delta | Specificity delta | F1@80 delta | MCC@80 delta | FP delta | FN delta |
|---:|---:|---:|---:|---:|---:|---:|
| -0.000140 | -0.000389 | 0.012097 | 0.000093 | 0.001021 | -3 | 3 |
