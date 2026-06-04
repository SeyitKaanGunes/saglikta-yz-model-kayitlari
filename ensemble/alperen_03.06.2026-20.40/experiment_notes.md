# OOF pair blend with alperen CatBoost seed ensemble - alperen_03.06.2026-20.40

## Amaç
Mevcut en iyi aday `ensemble/seyitkaangunes_28.05.2026-18.33` üstüne, yeni `catboost/alperen_03.06.2026-01.00` seed ensemble sinyalini ekleyerek kayda değer metrik artışı aramak.

Bu koşu yeni bir final-fit modeli eğitmez; mevcut OOF tahminleri üzerinden panel bazlı blend seçimi yapar. Amaç, daha sonra final-fit/prediction pipeline olarak paketlenecek daha güçlü aday kombinasyonu belirlemektir.

## Kısa Sonuç
Seçilen aday, `18.33 best_mcc_threshold` referansına göre aynı anda F1, MCC ve balanced accuracy tarafında artış verdi.

| metric | baseline_18_33_best_mcc | new | delta |
| --- | --- | --- | --- |
| macro_f1 | 0.925397 | 0.928856 | 0.003459 |
| macro_mcc | 0.640323 | 0.652158 | 0.011836 |
| macro_balanced_accuracy | 0.782087 | 0.784511 | 0.002424 |
| pooled_f1 | 0.904914 | 0.906973 | 0.002059 |
| pooled_mcc | 0.583165 | 0.597172 | 0.014008 |
| pooled_balanced_accuracy | 0.751467 | 0.763550 | 0.012083 |
| fp | 448.000000 | 420.000000 | -28.000000 |
| fn | 119.000000 | 131.000000 | 12.000000 |

## Seçilen Panel Blendleri
| dataset | blend | threshold_policy | threshold | f1 | mcc | balanced_accuracy | precision | recall | specificity | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cftr | ens_18_33:0.550+catboost_alperen_seed5:0.450 | best_f1 | 0.477585 | 0.956044 | 0.757587 | 0.864286 | 0.945652 | 0.966667 | 0.761905 | 16 | 5 | 3 | 87 |
| kanser | ens_01_08:0.525+catboost_alperen_seed5:0.475 | best_f1 | 0.361764 | 0.923077 | 0.734034 | 0.843843 | 0.886598 | 0.962687 | 0.725000 | 87 | 33 | 10 | 258 |
| master | base_catboost_single_panel:0.250+catboost_alperen_seed5:0.750 | best_f1 | 0.391949 | 0.898519 | 0.572930 | 0.754108 | 0.855939 | 0.945556 | 0.562660 | 440 | 342 | 117 | 2032 |
| pah | ens_18_33:1.000 | best_f1 | 0.019903 | 0.937785 | 0.544083 | 0.675806 | 0.885387 | 0.996774 | 0.354839 | 22 | 40 | 1 | 309 |

## Macro / Pooled Özet
| scope | f1 | mcc | balanced_accuracy | precision | recall | specificity | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| macro_equal_panel | 0.928856 | 0.652158 | 0.784511 | 0.893394 | 0.967921 | 0.601101 | 565 | 420 | 131 | 2686 |
| pooled_all_rows | 0.906973 | 0.597172 | 0.763550 | 0.864778 | 0.953497 | 0.573604 | 565 | 420 | 131 | 2686 |

## Yorum
- Macro F1 `+0.003459`, pooled F1 `+0.002059` arttı; bu artış önceki mikroskobik iyileştirmelerden daha büyüktür.
- Macro MCC `+0.011835`, pooled MCC `+0.014008` arttı.
- Pooled balanced accuracy `+0.012083` arttı.
- FP `448 -> 420` düştü; FN `119 -> 131` yükseldi. FN artışı `+12` olduğu için daha önce belirlenen `+20` red sınırının altında kaldı.
- PAH panelinde yeni harman güvenli F1 artışı vermediği için `18.33` sinyali korunmuştur.

## Dosyalar
- `selected_panel_blends.csv`: panel bazlı seçilen kaynaklar, ağırlıklar, threshold ve metrikler.
- `selected_blend_predictions.csv`: seçilen blend için OOF olasılıkları ve hard tahminler.
- `selected_summary.csv`: macro ve pooled özet metrikler.
- `comparison_to_18_33.csv`: mevcut referansa göre delta tablosu.
- `all_pair_candidate_scores.csv`: taranan single/pair adayların metrikleri.
- `model_params.json`: kaynak runlar, grid ve seçilen konfigürasyon.

## Risk
Bu skorlar hidden test değil, OOF tahminlerinden hesaplanmıştır. Adayın final kullanıma girmesi için aynı kombinasyonun final-fit prediction yolu ayrıca paketlenmelidir.
