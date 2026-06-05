# Prior-aware threshold selection - alperen_04.06.2026-22.20_threshold_recheck_21.45

## Amaç

Bu koşu, mevcut blend olasılıklarını değiştirmeden panel bazlı karar eşiklerini yeniden seçer. Birincil hedef pozitif sınıf F1'dir. MCC, specificity, precision ve FP/FN dengesi F1'i bozmayan adaylar arasında karar verdiren guardrail metrikleridir.

## Protokol

- Kaynak run: `ensemble\alperen_04.06.2026-21.45_fine_overlay_mcc`
- Primary prior: `0.80` pozitif sınıf
- F1 toleransı: expected `0.005`, observed `0.005`
- Recall guardrail: minimum `0.90`, best observed-F1 threshold'una göre maksimum düşüş `0.030`
- Seçim mantığı: F1 tolerans bandında kalan eşikler içinde MCC, specificity ve precision yüksek olan eşik seçildi.

## Özet Sonuç

| Scope | F1 | MCC | Balanced Acc | Precision | Recall | Specificity | F1@80% | MCC@80% | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.930978 | 0.668023 | 0.799175 | 0.900624 | 0.964931 | 0.633418 | 0.938694 | 0.663945 | 403 | 132 |
| Pooled | 0.909399 | 0.610276 | 0.772002 | 0.869495 | 0.953142 | 0.590863 | 0.927440 | 0.600228 | 403 | 132 |

## Kaynak Run'a Göre Değişim

| Scope | F1 delta | MCC delta | Specificity delta | F1@80% delta | MCC@80% delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | -0.000402 | -0.004043 | 0.000000 | -0.000402 | -0.003417 | 0 | 1 |
| Pooled | -0.000185 | -0.000727 | 0.000000 | -0.000185 | -0.000839 | 0 | 1 |

## Panel Eşikleri

| Panel | Threshold | F1 | MCC | Precision | Recall | Specificity | F1@80% | MCC@80% | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cftr | 0.500000 | 0.955056 | 0.774598 | 0.965909 | 0.944444 | 0.857143 | 0.953908 | 0.779325 | 3 | 5 |
| kanser | 0.391047 | 0.928826 | 0.753917 | 0.887755 | 0.973881 | 0.725000 | 0.953555 | 0.751511 | 33 | 7 |
| master | 0.333484 | 0.900821 | 0.585716 | 0.860899 | 0.944625 | 0.580563 | 0.921817 | 0.572431 | 328 | 119 |
| pah | 0.022301 | 0.939210 | 0.557859 | 0.887931 | 0.996774 | 0.370968 | 0.925496 | 0.552512 | 39 | 1 |

## Karar

Bu run yeni model eğitimi değildir; mevcut olasılıkların final dağılımına daha yakın bir eşik seçimiyle değerlendirilmesidir. Final skor patojenik F1 ise F1 kaybı yaratmayan eşikler korunur. MCC ve specificity yalnız F1 toleransı içinde karar verdirir.
