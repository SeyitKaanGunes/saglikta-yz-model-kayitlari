# Prior-aware threshold selection - alperen_05.06.2026-00.23_registry_stack_fn2_threshold_recheck

## Amaç

Bu koşu, mevcut blend olasılıklarını değiştirmeden panel bazlı karar eşiklerini yeniden seçer. Birincil hedef pozitif sınıf F1'dir. MCC, specificity, precision ve FP/FN dengesi F1'i bozmayan adaylar arasında karar verdiren guardrail metrikleridir.

## Protokol

- Kaynak run: `analysis\alperen_05.06.2026-00.02_registry_stack_logreg_fn2_registry_stacking_exploration`
- Primary prior: `0.80` pozitif sınıf
- F1 toleransı: expected `0.005`, observed `0.005`
- Recall guardrail: minimum `0.90`, best observed-F1 threshold'una göre maksimum düşüş `0.030`
- Seçim mantığı: F1 tolerans bandında kalan eşikler içinde MCC, specificity ve precision yüksek olan eşik seçildi.

## Özet Sonuç

| Scope | F1 | MCC | Balanced Acc | Precision | Recall | Specificity | F1@80% | MCC@80% | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.933928 | 0.683410 | 0.811403 | 0.907477 | 0.963192 | 0.659614 | 0.940766 | 0.678630 | 389 | 134 |
| Pooled | 0.911190 | 0.620141 | 0.778754 | 0.873372 | 0.952432 | 0.605076 | 0.928675 | 0.609729 | 389 | 134 |

## Kaynak Run'a Göre Değişim

| Scope | F1 delta | MCC delta | Specificity delta | F1@80% delta | MCC@80% delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |
| Pooled | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 |

## Panel Eşikleri

| Panel | Threshold | F1 | MCC | Precision | Recall | Specificity | F1@80% | MCC@80% | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cftr | 0.500000 | 0.955056 | 0.774598 | 0.965909 | 0.944444 | 0.857143 | 0.953908 | 0.779325 | 3 | 5 |
| kanser | 0.391047 | 0.936937 | 0.784873 | 0.905923 | 0.970149 | 0.775000 | 0.957510 | 0.777711 | 27 | 8 |
| master | 0.333484 | 0.901821 | 0.590904 | 0.862728 | 0.944625 | 0.586957 | 0.922537 | 0.577544 | 323 | 119 |
| pah | 0.095430 | 0.941896 | 0.583266 | 0.895349 | 0.993548 | 0.419355 | 0.929110 | 0.579940 | 36 | 2 |

## Karar

Bu run yeni model eğitimi değildir; mevcut olasılıkların final dağılımına daha yakın bir eşik seçimiyle değerlendirilmesidir. Final skor patojenik F1 ise F1 kaybı yaratmayan eşikler korunur. MCC ve specificity yalnız F1 toleransı içinde karar verdirir.
