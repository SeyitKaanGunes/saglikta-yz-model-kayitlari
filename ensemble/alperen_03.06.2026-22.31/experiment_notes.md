# PAH benign-aware blend search - alperen_03.06.2026-22.31

## Amaç

Bu koşu CFTR, KANSER ve MASTER tahminlerini kilitli tutar. Yalnız PAH için mevcut olasılığa alternatif model kaynakları kontrollü biçimde karıştırılır. Seçim F1@80 kaybını sınırlarken MCC ve specificity artışı arar.

## Kaynak

- Source run: `ensemble\alperen_03.06.2026-21.35`
- Locked panels: `cftr`, `kanser`, `master`
- Target panel: `pah`

## Seçilen PAH Adayı

- Candidate: `source_run_ens_19_37`
- Weights: `{"source_run_ens_19_37": 1.0}`
- Threshold: `0.014840`

| PAH metric | Baseline | Selected | Delta |
|---|---:|---:|---:|
| f1 | 0.939210 | 0.936236 | -0.002973 |
| mcc | 0.557859 | 0.553324 | -0.004535 |
| precision | 0.887931 | 0.903904 | 0.015973 |
| recall | 0.996774 | 0.970968 | -0.025806 |
| specificity | 0.370968 | 0.483871 | 0.112903 |
| f1_prior_80 | 0.925496 | 0.924731 | -0.000765 |
| mcc_prior_80 | 0.552512 | 0.559868 | 0.007356 |
| fp | 39 | 32 | -7 |
| fn | 1 | 9 | 8 |

## Genel Özet

| Scope | F1 | MCC | Specificity | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.928395 | 0.655123 | 0.637195 | 0.936504 | 0.651320 | 400 | 150 |
| Pooled | 0.906526 | 0.599840 | 0.593909 | 0.924438 | 0.587864 | 400 | 150 |

## Kaynak Run'a Göre Macro Değişim

| F1 delta | MCC delta | Specificity delta | F1@80 delta | MCC@80 delta | FP delta | FN delta |
|---:|---:|---:|---:|---:|---:|---:|
| -0.000743 | -0.001134 | 0.028226 | -0.000191 | 0.001839 | -7 | 8 |
