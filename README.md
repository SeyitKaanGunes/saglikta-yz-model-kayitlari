# Sağlıkta Yapay Zeka Model Kayıtları

Bu repo, yarışma modeli deneylerini standart klasör yapısıyla kaydetmek için oluşturuldu. Ham yarışma verileri repoya eklenmez.

Klasör standardı:

`<model_adi>/<github_hesabi>_<dd.MM.yyyy-HH.mm>/`

Örnekler:

- `catboost/seyitkaangunes_18.05.2026-13.34/`
- `xgboost/seyitkaangunes_18.05.2026-15.30/`
- `ensemble/seyitkaangunes_19.05.2026-10.15/`

Her koşu klasöründe beklenen dosyalar:

- `experiment_notes.md`: ön işlemler, kullanılan feature grupları, model iyileştirmeleri ve yorumlar
- `model_params.json`: model parametreleri ve eğitim/validasyon ayarları
- `models/`: mümkünse model dosyaları
- `results_summary.csv`: özet sonuç dosyası
- Gerekirse fold tahminleri, feature importance ve ek analiz CSV'leri

## Güncel Optimizasyon Hedefi

Yeni milestone modellerde hedef yalnız F1'i çok küçük artırmak değildir. Ana çizgi, F1'i güvenli aralıkta korurken MCC, balanced accuracy, specificity ve FP/FN dengesini birlikte iyileştirmektir.

Detaylı karar kuralı: `ensemble/balanced_metric_optimization_objective.md`

## Güncel Ana Adaylar

- Dengeli genel aday: `ensemble/alperen_04.06.2026-19.57_master_constrained`
- Dengeli genel referans: `ensemble/seyitkaangunes_03.06.2026-22.00`
- Score-first yedek: `ensemble/alperen_03.06.2026-20.40`
- PAH recall-safe referans: `ensemble/alperen_03.06.2026-21.35`
- PAH specificity-heavy alternatif: `ensemble/alperen_03.06.2026-22.45`
- PAH FN-guarded karar koşusu: `ensemble/alperen_04.06.2026-16.01_pah_fn_guarded`
- Preprocessing ablation suite: `analysis/alperen_04.06.2026-16.50_preprocessing_ablation`

`04.06.2026-19.57_master_constrained`, `22.00` üstünde yalnız MASTER panelini değiştirir. CFTR, KANSER ve PAH tahminleri kilitli kalır. Seçilen uncertain-band overlay adayı MASTER FP'yi `357 -> 334` indirir; MASTER MCC@80 `0.554198 -> 0.562104`, specificity `0.543478 -> 0.572890` olur. MASTER F1@80 `0.920351 -> 0.919976` ile pratikte sabit kalır; FN `108 -> 123` artar. Karar: dengeli genel aday olarak promote edilir.

`22.00`, lokal meta refinement sonrası dengeli genel referanstır. Yeni MASTER-constrained adayın dayandığı base run olarak korunur.

`21.35`, yeni model eğitimi değildir; `20.40` OOF olasılıklarını kullanarak 80/20 pozitif prior varsayımı altında panel bazlı threshold seçer. PAH FN-guarded karar koşusu sonrası PAH recall-safe referans olarak tutulur. Resmi skor yalnız pooled positive F1 olursa `20.40` score-first yedek aday olarak korunur.

`22.45`, `21.35` üstünde yalnız PAH panelini değiştirir. CFTR, KANSER ve MASTER tahminleri kilitli kalır; PAH olasılığı `current_21_35` ile eski bir CatBoost kaynağının `0.95/0.05` karışımıdır. PAH'ta F1@80 `0.925496 -> 0.925870`, MCC@80 `0.552512 -> 0.556597`, specificity `0.370968 -> 0.419355` olur; FP `39 -> 36`, FN `1 -> 4`. FN artışı PAH için fazla agresif olduğu için default değildir; specificity-heavy alternatif olarak saklanır.

`04.06.2026-16.01_pah_fn_guarded`, PAH için threshold-only, dar blend grid'i ve rank-normalized blend adaylarını `FN <= 2` default guardrail'iyle yeniden taradı. `FN <= 2` altında F1@80/MCC@80/specificity üçlüsünü birlikte iyileştiren aday bulunmadı. Karar: `keep_21_35_as_default`.

Preprocessing/model shortlist taraması: `analysis/alperen_03.06.2026-21.45`

Bu tarama mevcut CatBoost preprocessing adayları ile XGBoost, ExtraTrees ve RandomForest OOF kayıtlarını aynı F1-first/MCC-guarded kuralla yeniden skorladı. En iyi tekil aday CatBoost seed ensemble kaldı; ensemble operating point'i geçmediği için tekil model varsayılanı değiştirilmedi.

Preprocessing ablation suite: `analysis/alperen_04.06.2026-16.50_preprocessing_ablation`

Bu koşu missing-indicator, rank-normalized numeric feature, top-k feature selection ve benign-detector overlay adaylarını 5-fold CatBoost ile `21.35` referansına karşı taradı. Karar `keep_21_35_as_default`. PAH'ta bazı adaylar FP'yi `39 -> 35-37` bandına indirebildi, fakat FN `1 -> 11-18` bandına çıktığı ve F1@80/MCC@80 düştüğü için default yapılmadı.
