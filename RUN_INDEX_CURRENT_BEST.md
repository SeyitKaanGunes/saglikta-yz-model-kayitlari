# Run Index and Current Best Models

Bu dosya 22.06.2026 itibarıyla repo içindeki ana koşuları, veri konumlarını ve güncel en iyi model/sonuç kayıtlarını tek yerden gösterir.

## Veri

Ham eğitim CSV'leri repo içine pushlanmadı. Lokal ana proje klasöründe duruyor:

| Panel | Lokal dosya | Satır | Kolon | Label 1 | Label 0 |
|---|---|---:|---:|---:|---:|
| CFTR | `/Users/ytuna/Desktop/SYZ/EĞİTİM (TRAIN) SETLERİ/YARISMA_TRAIN_CFTR.csv` | 111 | 353 | 90 | 21 |
| KANSER | `/Users/ytuna/Desktop/SYZ/EĞİTİM (TRAIN) SETLERİ/YARISMA_TRAIN_KANSER.csv` | 388 | 353 | 268 | 120 |
| MASTER | `/Users/ytuna/Desktop/SYZ/EĞİTİM (TRAIN) SETLERİ/YARISMA_TRAIN_MASTER.csv` | 2931 | 353 | 2149 | 782 |
| PAH | `/Users/ytuna/Desktop/SYZ/EĞİTİM (TRAIN) SETLERİ/YARISMA_TRAIN_PAH.csv` | 372 | 353 | 310 | 62 |

Toplam full OOF kayıt: `3802` satır.

Frozen split kaydı:

- `analysis/alperen_05.06.2026-11.35_current_default_frozen_holdout_validation/holdout_assignment.csv`
- Dev: `3042` satır
- Holdout: `760` satır

## Ana Koşu Klasörleri

| Amaç | Klasör | Ne zaman bakılır |
|---|---|---|
| Güncel gerçek aday | `ensemble/Tunahan__2026-06-22_1944__fp_consensus_specialist_sprint/` | Son seçilen full OOF + frozen guard adayı için |
| FN restore diagnostic | `ensemble/Tunahan__2026-06-22_2021__fn_restore_specialist_sprint/` | Negatif tahminleri geri pozitif yapma denemesi; güvenli kazanım bulamadı |
| Önceki FP specialist lideri | `ensemble/Tunahan__2026-06-19_1540__fp_specialist_refinement_sprint/` | Güncel consensus adayının baseline'ı için |
| Önceki MASTER guard lideri | `ensemble/Tunahan__2026-06-19_1524__master_guard_refinement_sprint/` | Güncel FP specialist adayının baseline'ı için |
| Denenmemiş taktiklerden gelen önceki lider | `ensemble/Tunahan__2026-06-19_1510__untried_gap_f1_mcc_sprint/` | Güncel adayın baseline router'ı için |
| Meta-stack diagnostic | `ensemble/Tunahan__2026-06-19_1522__meta_stack_refinement_sprint/` | Full OOF'ta yükselip holdout'ta bozulan meta-stack adaylarını incelemek için |
| Nested meta-stack diagnostic | `ensemble/Tunahan__2026-06-19_1529__nested_meta_stack_refinement_sprint/` | Meta-stack overfit kontrolü; fold-out meta-stack baseline'ı geçemedi |
| Fold-stability router diagnostic | `ensemble/Tunahan__2026-06-19_1534__fold_stability_router_sprint/` | Panel kaynakları dev-fold stabilitesine göre seçildi; current router hâlâ en güçlü |
| Güncel gerçek aday araması | `ensemble/Tunahan__2026-06-05_1418__friend_registry_long_night_f1_mcc_search/` | Arkadaş modelleri üstünden gerçek blend/router araması için |
| Panel bazlı en iyi değer arşivi | `ensemble/Tunahan__2026-06-05_1432__panel_best_full_run_values/` | CFTR/KANSER/MASTER/PAH için ayrı ayrı en iyi panel değerlerine bakmak için |
| Arkadaşların önceki current-best özeti | `ensemble/current_best_experiment_summary.md` | Alperen/Seyit çizgisinin geçmiş karar notu için |
| Frozen holdout audit | `analysis/alperen_05.06.2026-11.35_current_default_frozen_holdout_validation/` | 20% pseudo-hidden split protokolü ve baseline için |
| Tunahan deployable hidden-stress aday | `ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/` | Paketlenebilir guarded router kontrolü için |
| Agresif denenmemiş taktik sprinti | `ensemble/Tunahan__2026-06-05_1405__aggressive_untried_f1_mcc_sprint/` | Diagnostic; baseline geçemedi |

## Güncel Gerçek Aday

Ana gerçek aday koşusu:

- Klasör: `ensemble/Tunahan__2026-06-22_1944__fp_consensus_specialist_sprint/`
- Manifest: `manifests/final_fp_consensus_specialist_router.json`
- Karar tablosu: `metrics/final_decision_table.csv`
- Full prediction: `predictions/selected_candidate_all_oof_predictions.csv`
- Holdout prediction: `predictions/selected_candidate_holdout_predictions.csv`

Seçilen aday:

- ID: `fp_consensus__rf_consensus_with_missing_master_kanser_d4_l8_q70`
- Baseline: `ensemble/Tunahan__2026-06-19_1540__fp_specialist_refinement_sprint`
- Specialist: RandomForest consensus false-positive specialist
- Paneller: `MASTER`, `KANSER`
- Consensus: seeds `7,42,101,404,2026`, aggregate `q70`
- Base threshold: `MASTER=0.20`, `KANSER=0.62`, `PAH=0.105`, `CFTR=0.21`
- FP guard threshold: `MASTER=0.72`, `KANSER=0.59`
- Yöntem: mevcut router pozitiflerinin bir kısmını raw-feature FP consensus specialist ile negatif'e çevirme
- Ham veri: pushlanmadı; yalnız prediction/metric/manifest artefaktları tutuldu

Full OOF ve frozen holdout karşılaştırması:

| Metrik | Önceki FP specialist | Yeni gerçek aday | Fark |
|---|---:|---:|---:|
| Full OOF Macro F1 | 0.934780 | 0.935205 | +0.000424 |
| Full OOF Macro MCC | 0.689463 | 0.691026 | +0.001563 |
| Full OOF Macro F1@80 | 0.941704 | 0.941951 | +0.000247 |
| Full OOF Macro MCC@80 | 0.685811 | 0.687273 | +0.001462 |
| Frozen Macro F1@80 | 0.942042 | 0.942042 | +0.000000 |
| Frozen Macro MCC@80 | 0.692571 | 0.692571 | +0.000000 |
| Full MASTER F1 | 0.902623 | 0.902623 | +0.000000 |
| Full MASTER MCC | 0.595042 | 0.595042 | +0.000000 |
| Full KANSER F1 | 0.938628 | 0.940325 | +0.001697 |
| Full KANSER MCC | 0.791131 | 0.797383 | +0.006253 |

Bu aday, önceki FP specialist çizgisini ve frozen holdout skorunu koruyup KANSER tarafında consensus raw-feature false-positive specialist ile ek kazanım sağlar. Dev fold-out kontrolü de düşmediği için güncel ana adaydır.

FN restore diagnostic:

- Klasör: `ensemble/Tunahan__2026-06-22_2021__fn_restore_specialist_sprint`
- Denenen: baseline negatiflerini raw-feature specialist ile pozitif'e geri çevirme
- Değerlendirilen aday: `193`
- Sonuç: hiçbir aday acceptance guard'ı geçmedi; güncel FP consensus lideri korundu.
- En iyi restore adayları Full Macro F1'i çok küçük artırsa da Macro MCC'yi düşürdüğü için ana aday yapılmadı.

Önceki FP specialist lideri:

- Klasör: `ensemble/Tunahan__2026-06-19_1540__fp_specialist_refinement_sprint`
- Seçilen: `fp_specialist__et_with_missing_master_kanser_d3_l8`
- Full OOF Macro F1/MCC: `0.934780 / 0.689463`
- Frozen Macro F1@80/MCC@80: `0.942042 / 0.692571`

Önceki MASTER guard lideri:

- Klasör: `ensemble/Tunahan__2026-06-19_1524__master_guard_refinement_sprint`
- Seçilen: `master_disagreement_guard_m0.015__analysis_alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration`
- Full OOF Macro F1/MCC: `0.934357 / 0.687899`
- Frozen Macro F1@80/MCC@80: `0.940787 / 0.685579`

Önceki önemli baseline:

- Klasör: `ensemble/Tunahan__2026-06-19_1510__untried_gap_f1_mcc_sprint/`
- Seçilen: `router__best_dev_panel_objective`
- Full OOF Macro F1/MCC: `0.934307 / 0.687641`
- Frozen Macro F1@80/MCC@80: `0.940787 / 0.685579`

Meta-stack diagnostic:

- Klasör: `ensemble/Tunahan__2026-06-19_1522__meta_stack_refinement_sprint/`
- En iyi diagnostic adaylar full OOF'ta `0.9377 / 0.6981` seviyesine çıktı.
- Ancak frozen holdout guard'ı bozduğu için ana aday yapılmadı.

Nested meta-stack diagnostic:

- Klasör: `ensemble/Tunahan__2026-06-19_1529__nested_meta_stack_refinement_sprint/`
- Dev tarafında fold-out meta tahmin üretilince meta-stack kazancı kayboldu.
- Sonuç: ana aday yine `ensemble/Tunahan__2026-06-19_1524__master_guard_refinement_sprint`.
- Yorum: düz meta-stack full OOF skorunu şişiriyor; bundan sonraki stack denemeleri mutlaka nested/fold-stable seçilmeli.

Fold-stability router diagnostic:

- Klasör: `ensemble/Tunahan__2026-06-19_1534__fold_stability_router_sprint/`
- Panel kaynakları dev fold'larında threshold yeniden öğrenilerek skorlandı.
- 751 router kombinasyonu denendi.
- Sonuç: fold-stable seçimler current router/MASTER guard çizgisini geçemedi; ana aday değişmedi.

## Panel Bazlı En İyi Değer Arşivi

Panel-best full run klasörü:

- Klasör: `ensemble/Tunahan__2026-06-05_1432__panel_best_full_run_values/`
- Full prediction: `predictions/panel_best_full_oof_predictions.csv`
- Dev prediction: `predictions/panel_best_dev_predictions.csv`
- Holdout prediction: `predictions/panel_best_holdout_predictions.csv`
- Model seçimleri: `metrics/panel_best_model_choices.csv`
- Holdout özet: `metrics/panel_best_holdout_summary.csv`
- Manifest: `manifests/panel_best_full_run_manifest.json`

Satır sayıları:

| Dosya | Satır | Açıklama |
|---|---:|---|
| `panel_best_full_oof_predictions.csv` | 3802 | Tüm full OOF kayıt |
| `panel_best_dev_predictions.csv` | 3042 | Dev split |
| `panel_best_holdout_predictions.csv` | 760 | Frozen holdout split |

Panel-best holdout @80:

| Panel | Kimden | Model / aday | F1 | MCC | Precision | Recall | Specificity | FP | FN |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CFTR | Seyit | `ensemble/seyitkaangunes_28.05.2026-16.47` | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0 | 0 |
| KANSER | Tunahan + Alperen | `alperen_00.58 + alperen_00.02 rank-blend` | 0.970252 | 0.845646 | 0.959276 | 0.981481 | 0.833333 | 4 | 1 |
| MASTER | Tunahan guard + Alperen | `alperen_00.58 + alperen_21.26 MASTER guard` | 0.910768 | 0.529676 | 0.898614 | 0.923256 | 0.583333 | 65 | 33 |
| PAH | Seyit | `randomforest/seyitkaangunes_28.05.2026-00.45 seed52` | 0.951886 | 0.736437 | 0.921914 | 0.983871 | 0.666667 | 4 | 1 |

Panel-best macro holdout @80:

- Macro F1: `0.958226`
- Macro MCC: `0.777940`
- Pooled F1: `0.923602`
- Pooled MCC: `0.595100`

Not: Bu klasör panel bazlı en iyi değerleri saklar. Tek bir doğal model gibi yorumlanmamalı; her panelde farklı en iyi aday seçilmiştir.

## Deployable Hidden-Stress Adayı

Klasör:

- `ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/`

Özet dosyalar:

- `metrics/combined_candidate_projection.csv`
- `manifests/combined_router_manifest.json`
- `predictions/*_combined_candidate_smoke.csv`

Projection değerleri:

| Senaryo | Macro F1 | Macro MCC | MASTER F1 | MASTER MCC | PAH F1 | PAH MCC |
|---|---:|---:|---:|---:|---:|---:|
| current_router | 0.827530 | 0.730038 | 0.648352 | 0.587091 | 0.861111 | 0.647386 |
| master_guarded_router | 0.836030 | 0.740367 | 0.682353 | 0.628410 | 0.861111 | 0.647386 |
| pah_blend_router | 0.828919 | 0.732223 | 0.648352 | 0.587091 | 0.866667 | 0.656128 |
| master_guard_plus_pah_blend | 0.837419 | 0.742552 | 0.682353 | 0.628410 | 0.866667 | 0.656128 |

Bu aday paketlenebilir/deployable taraf için tutulur. Arkadaş registry frozen skorlarıyla birebir aynı bağlamda değildir.

## Diagnostic Agresif Sprint

Klasör:

- `ensemble/Tunahan__2026-06-05_1405__aggressive_untried_f1_mcc_sprint/`

Önemli dosyalar:

- `metrics/final_decision_table.csv`
- `metrics/model_registry_scoreboard.csv`
- `metrics/cleanlab_label_quality.csv`
- `metrics/prior_shift_ablation.csv`
- `metrics/guard_ablation.csv`
- `reports/aggressive_untried_f1_mcc_summary.md`

Sonuç:

- Baseline: `master_guard_plus_pah_blend`
- Macro F1/MCC: `0.837419 / 0.742552`
- Yeni agresif adaylar baseline geçemedi.
- Bu klasör diagnostic olarak tutulur.

## Karar Özeti

Kısa karar:

1. Skor/frozen registry açısından ana güncel aday:
   - `ensemble/Tunahan__2026-06-05_1418__friend_registry_long_night_f1_mcc_search`
   - Seçilen: `00.58 + 00.02 rank-average`
   - Macro F1/MCC @80: `0.940654 / 0.685744`

2. Panel bazlı en iyi değerleri görmek için:
   - `ensemble/Tunahan__2026-06-05_1432__panel_best_full_run_values`
   - Macro F1/MCC @80: `0.958226 / 0.777940`
   - Bu kayıt panel-wise best/oracle-style değer arşividir.

3. Deployable hidden-stress kontrol için:
   - `ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate`
   - Macro F1/MCC projection: `0.837419 / 0.742552`

4. Ham veri silinmedi:
   - Full OOF/prediction kayıtları 3802 satırdır.
   - 760 satırlık dosyalar sadece frozen holdout parçasıdır.
