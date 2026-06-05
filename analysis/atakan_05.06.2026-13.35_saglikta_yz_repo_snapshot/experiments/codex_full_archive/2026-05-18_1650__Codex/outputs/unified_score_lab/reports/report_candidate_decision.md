# Report Strategy Decision

Bu doküman raporu yazmak için değil, rapora girecek en güçlü teknik çizgiyi seçmek için üretildi.

## Ana Karar

- Ana teknik çizgi: `score-max tekil ana model`.
- Seçilen aday: `random_6_group_fill_flags_panel_weighted_all_labeled_d5`, seed `7`.
- Leaderboard proxy: `0.8672`; mevcut score-max çıpası rapor ana adayı olarak korunuyor.
- Official-like MASTER F1/MCC: `0.5846` / `0.5116`.
- Panel no-overlap mean F1: `0.8333`.
- KANSER / PAH / CFTR F1: `0.8000` / `0.8333` / `0.8667`.

## Neden Bu Çizgi?

- En yüksek proxy skor çizgisi panel-weighted training ve OOF target encoding ile geldi.
- KANSER darboğazı önceki güçlü adaylara göre belirgin iyileşti; raporda panel-aware generalization ana savunma noktası olacak.
- Benign-heavy stres testinde official-like F1/MCC önceki robust çıpayı geçiyor; bu yüzden sadece leaderboard'a overfit görünen bir seçim değil.
- Weighted ensemble daha sakin bir backup olarak duruyor ama ana skor adayı değil.
- Hard-negative reweighting official-like stres hedefini ayrıca geçti; bu sonuç ana model değil, güçlü robustness ablation'ı olarak kullanılmalı.
- Agresif hard-negative proxy varyantı daha yüksek proxy verdi, fakat official-like çöküşü nedeniyle yüksek riskli diagnostic olarak tutuldu.

## En İyi Seçenekler

| option | status | current_candidate | leaderboard_proxy | official_like_f1 | official_like_mcc | kanser_f1 | risk_level |
| --- | --- | --- | --- | --- | --- | --- | --- |
| score-max tekil ana model | primary_recommendation | random_6_group_fill_flags_panel_weighted_all_labeled_d5 | 0.8672 | 0.5846 | 0.5116 | 0.8000 | medium |
| weighted ensemble backup | backup | best_ensemble | 0.8593 | 0.5182 | 0.4343 | 0.7735 | low |
| official-like optimized seed | analysis_candidate | regularized_depth5_te_all_labeled | n/a | 0.5973 | 0.5353 | n/a | medium |
| panel-specific / panel-weighted model | primary_component | random_6_group_fill_flags_panel_weighted_all_labeled_d5 | 0.8607 | 0.5074 | 0.4197 | 0.8000 | medium |
| hard-negative reweighted model | official_like_specialist | hn_scoremax_m3_q85 | 0.8549 | 0.6009 | 0.5365 | 0.7925 | medium_high |
| hard-negative aggressive proxy model | diagnostic_high_proxy | hn_scoremax_m3_q85 | 0.8730 | 0.4188 | 0.3111 | 0.8000 | high |
| calibration-only variant | implemented_support | threshold policies already produced | n/a | n/a | n/a | n/a | low |
| external bioinformatics scores | not_feasible_current_csv | AlphaMissense / REVEL / CADD / ClinVar | n/a | n/a | n/a | n/a | low |

## Stres Testi Özeti

| option_label | balanced_master_f1 | official_like_f1 | official_like_mcc | panel_no_overlap_mean_f1 | kanser_f1 | pah_f1 | cftr_f1 | leaderboard_proxy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| score_max_best_leaderboard_proxy | 0.9011 | 0.5846 | 0.5116 | 0.8333 | 0.8000 | 0.8333 | 0.8667 | 0.8672 |
| score_max_weighted_ensemble | 0.8964 | 0.5182 | 0.4343 | 0.8221 | 0.7735 | 0.8356 | 0.8573 | 0.8593 |
| best_official_like_seed | 0.8927 | 0.5973 | 0.5353 | 0.7889 | 0.7368 | 0.8299 | 0.8000 | 0.8408 |
| perfection_reference | 0.8984 | 0.5263 | 0.4449 | 0.8019 | 0.7375 | 0.8230 | 0.8453 | 0.8501 |
| hard_negative_best_official_like | 0.8979 | 0.6009 | 0.5365 | 0.8120 | 0.7925 | 0.8310 | 0.8125 | 0.8549 |
| hard_negative_best_proxy | 0.9005 | 0.4188 | 0.3111 | 0.8455 | 0.8000 | 0.8333 | 0.9032 | 0.8730 |

## Hard-Negative Bulgusu

- Official-like uzman aday: `hn_scoremax_m3_q85`, seed `7`.
- Official-like MASTER F1/MCC: `0.6009` / `0.5365`; bu turda `0.60+` F1 hedefi görüldü.
- Panel no-overlap mean/KANSER F1: `0.8120` / `0.7925`; KANSER default skor ana eşik olan `0.8000` seviyesinin az altında kaldı.
- Bu nedenle raporda robustness/hard-negative ablation olarak güçlü, ama tek başına ana teslim adayı değil.
- En agresif proxy aday: `hn_scoremax_m3_q85`, seed `2026` ile proxy `0.8730`.
- Aynı adayın official-like F1/MCC değeri `0.4188` / `0.3111` olduğu için risk etiketi yüksek.

## Dış Biyoinformatik Özellikler

- AlphaMissense, REVEL, CADD ve ClinVar raporda literatür/üst seviye yöntem çerçevesi olarak kullanılmalı.
- Mevcut CSV anonim: gene, HGVS, koordinat, REF/ALT alanları yok; bu yüzden dış skorlar şu an ana modele eklenmemeli.
- Test/ek veri paketinde eşleştirilebilir alan çıkarsa dış skor feature denemesi ayrı track olarak açılmalı.

| external_feature_need | available | decision |
| --- | --- | --- |
| gene_symbol | False | not_feasible_with_current_anonymized_csv |
| genomic_coordinate | False | not_feasible_with_current_anonymized_csv |
| allele_change | False | not_feasible_with_current_anonymized_csv |
| protein_or_hgvs | False | not_feasible_with_current_anonymized_csv |
| known_external_scores | False | not_feasible_with_current_anonymized_csv |
| anonymous_feature_matrix | True | use_competition_matrix_only; no variant-coordinate join |

## Leakage ve Savunulabilirlik

- Kontrol edilen schema sayısı: `19`.
- Leakage feature bulunan schema sayısı: `0`.
- Target encoding kullanılan modeller OOF/train-fold mantığıyla üretildi; validasyon etiketi mapping öğrenimine girmiyor.
- Panel no-overlap sonuçları MASTER overlap dışı satırlarla hesaplanıyor.

## Sonraki En Mantıklı İyileştirme

- Hard-negative reweighting official-like F1'i `0.60+` seviyesine taşıdı; sıradaki iş bunu seed-stable hale getirmek.
- En mantıklı devam: hard-negative + score-max seed ensemble, ardından KANSER default F1'i `0.8000+` üstünde tutan threshold/panel guardrail.
- Rapor omurgası şimdilik score-max ana model + hard-negative robustness ablation + dış veri feasibility çerçevesi olmalı.

## Kaynak Çerçevesi

- TEKNOFEST Sağlıkta Yapay Zeka yarışma sayfası ve 2026 şartnamesi.
- AlphaMissense: proteome-wide missense pathogenicity prediction.
- REVEL: rare missense variant ensemble learner.
- CADD: combined annotation dependent depletion.
- ClinVar: clinical variant interpretation archive.
