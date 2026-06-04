# Prior-aware threshold selection - alperen_03.06.2026-21.35

## Amaç

Bu koşu, mevcut blend olasılıklarını değiştirmeden panel bazlı karar eşiklerini yeniden seçer. Birincil hedef pozitif sınıf F1'dir. MCC, specificity, precision ve FP/FN dengesi F1'i bozmayan adaylar arasında karar verdiren guardrail metrikleridir.

## Protokol

- Kaynak run: `ensemble\alperen_03.06.2026-20.40`
- Primary prior: `0.80` pozitif sınıf
- F1 toleransı: expected `0.005`, observed `0.005`
- Recall guardrail: minimum `0.90`, best observed-F1 threshold'una göre maksimum düşüş `0.030`
- Seçim mantığı: F1 tolerans bandında kalan eşikler içinde MCC, specificity ve precision yüksek olan eşik seçildi.

## Özet Sonuç

| Scope | F1 | MCC | Balanced Acc | Precision | Recall | Specificity | F1@80% | MCC@80% | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.929138 | 0.656257 | 0.787805 | 0.894954 | 0.966641 | 0.608969 | 0.936695 | 0.649481 | 407 | 142 |
| Pooled | 0.906933 | 0.599809 | 0.768197 | 0.867943 | 0.949592 | 0.586802 | 0.925126 | 0.588720 | 407 | 142 |

## Kaynak Run'a Göre Değişim

| Scope | F1 delta | MCC delta | Specificity delta | F1@80% delta | MCC@80% delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.000282 | 0.004099 | 0.007869 | 0.000188 | 0.003673 | -13 | 11 |
| Pooled | -0.000039 | 0.002636 | 0.013198 | -0.000556 | 0.001334 | -13 | 11 |

## Panel Eşikleri

| Panel | Threshold | F1 | MCC | Precision | Recall | Specificity | F1@80% | MCC@80% | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cftr | 0.477437 | 0.956044 | 0.757587 | 0.945652 | 0.966667 | 0.761905 | 0.954172 | 0.760132 | 5 | 3 |
| kanser | 0.361089 | 0.923077 | 0.734034 | 0.886598 | 0.962687 | 0.725000 | 0.947789 | 0.724187 | 33 | 10 |
| master | 0.406059 | 0.898222 | 0.575548 | 0.859634 | 0.940437 | 0.578005 | 0.919322 | 0.561093 | 330 | 128 |
| pah | 0.020000 | 0.939210 | 0.557859 | 0.887931 | 0.996774 | 0.370968 | 0.925496 | 0.552512 | 39 | 1 |

## Karar

Bu run yeni model eğitimi değildir; mevcut olasılıkların final dağılımına daha yakın bir eşik seçimiyle değerlendirilmesidir. Final skor patojenik F1 ise F1 kaybı yaratmayan eşikler korunur. MCC ve specificity yalnız F1 toleransı içinde karar verdirir.
