# Run Index and Current Best Models

Bu dosya 05.06.2026 itibarıyla repo içindeki ana koşuları, veri konumlarını ve güncel en iyi model/sonuç kayıtlarını tek yerden gösterir.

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
| Güncel gerçek aday araması | `ensemble/Tunahan__2026-06-05_1418__friend_registry_long_night_f1_mcc_search/` | Arkadaş modelleri üstünden gerçek blend/router araması için |
| Panel bazlı en iyi değer arşivi | `ensemble/Tunahan__2026-06-05_1432__panel_best_full_run_values/` | CFTR/KANSER/MASTER/PAH için ayrı ayrı en iyi panel değerlerine bakmak için |
| Arkadaşların önceki current-best özeti | `ensemble/current_best_experiment_summary.md` | Alperen/Seyit çizgisinin geçmiş karar notu için |
| Frozen holdout audit | `analysis/alperen_05.06.2026-11.35_current_default_frozen_holdout_validation/` | 20% pseudo-hidden split protokolü ve baseline için |
| Tunahan deployable hidden-stress aday | `ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/` | Paketlenebilir guarded router kontrolü için |
| Agresif denenmemiş taktik sprinti | `ensemble/Tunahan__2026-06-05_1405__aggressive_untried_f1_mcc_sprint/` | Diagnostic; baseline geçemedi |

## Güncel Gerçek Aday

Ana gerçek aday koşusu:

- Klasör: `ensemble/Tunahan__2026-06-05_1418__friend_registry_long_night_f1_mcc_search/`
- Manifest: `manifests/final_friend_registry_router.json`
- Karar tablosu: `metrics/final_decision_table.csv`
- Full prediction: `predictions/selected_candidate_all_oof_predictions.csv`
- Dev prediction: `predictions/selected_candidate_dev_predictions.csv`
- Holdout prediction: `predictions/selected_candidate_frozen_holdout_predictions.csv`

Seçilen aday:

- ID: `blend__base_4b98a17b78__partner_5c87429002__w0.65__rank_average`
- Kaynak 1: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0`
- Kaynak 2: `analysis/alperen_05.06.2026-00.02_registry_stack_logreg_fn2_registry_stacking_exploration`
- Yöntem: rank-average blend
- Ağırlık: `0.35 / 0.65`

Frozen holdout @80:

| Metrik | Eski arkadaş baseline | Yeni gerçek aday | Fark |
|---|---:|---:|---:|
| Macro F1 | 0.938020 | 0.940654 | +0.002633 |
| Macro MCC | 0.666123 | 0.685744 | +0.019621 |
| Pooled F1 | 0.919559 | 0.919983 | +0.000424 |
| Pooled MCC | 0.566795 | 0.575552 | +0.008757 |

Bu aday, tek bir prediction-level blend olarak değerlendirilen ana güncel adaydır.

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
