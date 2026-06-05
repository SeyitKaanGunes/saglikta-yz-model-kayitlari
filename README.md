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

- Güncel ana aday: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0`
- MCC/specificity dengeli registry-stacking alternatifi: `ensemble/alperen_05.06.2026-00.02_registry_stack_fn2`
- MCC/specificity-heavy registry-stacking alternatifi: `analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration`
- Current default pseudo-hidden fold audit: `analysis/alperen_05.06.2026-09.30_pseudo_hidden_candidate_audit`
- Current-reference preprocessing ablation: `analysis/alperen_05.06.2026-09.45_targeted_current_ref_preprocessing_ablation`
- Current model-diversity rescore: `analysis/alperen_05.06.2026-10.05_model_diversity_rescore`
- Current-reference benign resampling ablation: `analysis/alperen_05.06.2026-10.25_benign_resampling_current_ref_preprocessing_ablation`
- Current default frozen pseudo-hidden holdout: `analysis/alperen_05.06.2026-11.35_current_default_frozen_holdout_validation`
- Önceki ana aday: `ensemble/alperen_04.06.2026-22.25_second_order_kanser_overlay`
- Önceki fine overlay adayı: `ensemble/alperen_04.06.2026-21.45_fine_overlay_mcc`
- MCC/specificity önceki ana aday: `ensemble/alperen_04.06.2026-21.26_error_region_mcc_specificity`
- FN-safe score-balanced alternatif: `ensemble/alperen_04.06.2026-20.41_error_region_conditional_combo`
- Specificity-first dengeli aday: `ensemble/alperen_04.06.2026-19.57_master_constrained`
- MASTER score-balanced exploration adayı: `ensemble/alperen_04.06.2026-20.27_master_error_region_balanced`
- PAH conditional-threshold exploration: `analysis/alperen_04.06.2026-20.41_conditional_thresholds`
- Dengeli genel referans: `ensemble/seyitkaangunes_03.06.2026-22.00`
- Score-first yedek: `ensemble/alperen_03.06.2026-20.40`
- PAH recall-safe referans: `ensemble/alperen_03.06.2026-21.35`
- PAH specificity-heavy alternatif: `ensemble/alperen_03.06.2026-22.45`
- PAH FN-guarded karar koşusu: `ensemble/alperen_04.06.2026-16.01_pah_fn_guarded`
- Error-region exploration suite: `analysis/alperen_04.06.2026-20.27_error_region_exploration`
- Preprocessing ablation suite: `analysis/alperen_04.06.2026-16.50_preprocessing_ablation`

`04.06.2026-19.57_master_constrained`, `22.00` üstünde yalnız MASTER panelini değiştirir. CFTR, KANSER ve PAH tahminleri kilitli kalır. Seçilen uncertain-band overlay adayı MASTER FP'yi `357 -> 334` indirir; MASTER MCC@80 `0.554198 -> 0.562104`, specificity `0.543478 -> 0.572890` olur. MASTER F1@80 `0.920351 -> 0.919976` ile pratikte sabit kalır; FN `108 -> 123` artar. Karar: dengeli genel aday olarak promote edilir.

`05.06.2026-00.58_registry_stack_fn0`, `22.25_second_order_kanser_overlay` üstünde fold-safe logistic registry-stacking düzeltmeleri kullanır. Kaynak havuzu `109` registry prediction dosyasıdır; panel başına `56` logistic meta config denenmiştir. CFTR ve PAH kilitli kalır; KANSER ve MASTER için seçilen adaylarda panel bazlı `FN_delta <= 0` guardrail uygulanır. `22.25`e göre pooled F1@80 `+0.000803`, pooled MCC@80 `+0.005582`, specificity `+0.007107` artar; FP `-7`, FN `0` olur. Yanlış negatif artırmadan F1/MCC/specificity birlikte iyileştiği için güncel ana adaydır.

`05.06.2026-09.30_pseudo_hidden_candidate_audit`, `00.58_fn0`, `00.02_fn2` ve agresif registry-stack adaylarını mevcut OOF fold'ları üstünde stres testine soktu. `00.58_fn0` için `20` panel-fold içinde negatif F1@80 veya MCC@80 deltası oluşmadı; yalnız `7` tahmin değişti, bunların `7`si de hata düzeltmesiydi ve yeni hata üretilmedi. Bu nedenle current default kararı `low_fragility` olarak desteklenir. `00.02_fn2` ve agresif stacking ise daha fazla FP azaltmasına rağmen yeni hata/FN ürettiği için alternatif çizgide kalır.

`05.06.2026-09.45_targeted_current_ref_preprocessing_ablation`, current `00.58_fn0` referansına karşı MASTER ve PAH için missingness feature'ları, rank-normalized numeric feature'lar, top-k feature selection ve benign-detector overlay adaylarını test etti. Üretilen bazı tablolardaki `baseline_21_35` etiketi bu koşuda legacy isimdir; referans current `00.58_fn0`dır. PAH'ta specificity artışı veren adaylar FN'yi `0 -> 9-15` bandına taşıdı; MASTER adayları da F1@80/MCC@80/specificity dengesini current referansın üstüne çıkaramadı. Karar: `keep_current_00_58_as_default`.

`05.06.2026-10.05_model_diversity_rescore`, mevcut CatBoost, XGBoost, ExtraTrees ve RandomForest OOF/CV kayıtlarını aynı prior-aware metriklerle yeniden skorladı. En iyi tekil aday CatBoost `seyitkaangunes_03.06.2026-20.32` oldu (`macro F1@80=0.934726`, `MCC@80=0.637423`), ancak current ensemble çizgisi (`macro F1@80=0.940288`, `MCC@80=0.674792`) daha güçlü kaldı. Yeni tekil model ailesi default yapılmadı; model çeşitliliği yalnız kontrollü blend/meta-source olarak anlamlıdır.

`05.06.2026-10.25_benign_resampling_current_ref_preprocessing_ablation`, sentetik veri hattına daha güvenli bir ön kontrol olarak fold-local benign oversampling denedi. PAH specificity `0.370968 -> 0.419355` olsa da FN `0 -> 13` çıktı; MASTER tarafında FN `119 -> 88` düşerken FP `322 -> 399` oldu ve MCC@80 geriledi. Karar: resampling/synthetic-adjacent hat default yapılmaz; PDR'da ancak reddedilmiş ablation olarak raporlanabilir.

`05.06.2026-11.35_current_default_frozen_holdout_validation`, `22.25`, `00.58_fn0`, `00.02_fn2` ve agresif registry-stack adaylarını sabit `20%` stratified pseudo-hidden holdout üstünde karşılaştırdı. Threshold seçimi yalnız dev splitte yapıldı ve holdout'a aynen uygulandı. `00.58_fn0`, holdoutta `22.25`e göre F1@80/MCC@80/specificity/FP/FN açısından birebir aynı kaldı; bu nedenle evidence etiketi `no_holdout_degradation_only` olarak yazıldı. Karar: current default korunur, ancak bu artefakt bağımsız lift değil, bağımsız zarar-göstermeme kanıtıdır.

`05.06.2026-00.02_registry_stack_fn2`, `22.25_second_order_kanser_overlay` üstünde daha esnek `FN_delta <= 2` guardrail ile KANSER, MASTER ve PAH düzeltmeleri seçer. `22.25`e göre pooled F1@80 `+0.000707`, pooled MCC@80 `+0.006263`, specificity `+0.011168` artar; FP `-11`, FN `+3` olur. Final skoru specificity/MCC tarafını daha fazla ödüllendirirse dengeli alternatif olarak saklanır.

`04.06.2026-23.36_registry_stack_logreg_full` analizi daha agresif MCC/specificity-heavy alternatiftir. `22.25`e göre pooled MCC@80 `+0.008471`, specificity `+0.020305`, FP `-20` verir; ancak FN `+9` olduğu için default yapılmadı.

`04.06.2026-22.25_second_order_kanser_overlay`, `21.45_fine_overlay_mcc` üstünde yalnız KANSER paneline ikinci-derece fold-safe uncertainty overlay uygular; CFTR, MASTER ve PAH değişmez. `21.45`e göre KANSER F1@80 `+0.002927`, MCC@80 `+0.017720`, specificity `+0.025000` artar; KANSER FP `-3`, FN `0` olur. Pooled F1@80 `+0.000344`, pooled MCC@80 `+0.002399`, specificity `+0.003046` artar; toplam FP `-3`, FN `0` olur. Bu aday `00.02` öncesi ana aday olarak korunur.

`04.06.2026-21.45_fine_overlay_mcc`, `20.41_error_region_conditional_combo` üstünde KANSER ve MASTER için daha ince uncertainty-overlay grid'i kullanır; CFTR ve PAH değişmez. `21.26_error_region_mcc_specificity` ile kıyaslandığında pooled F1@80 `+0.000327`, pooled MCC@80 `+0.000910`, macro F1@80 `+0.000736`, macro MCC@80 `+0.003580` artar; toplam FN `-3` azalır, FP `+2` artar. `19.57_master_constrained` ile kıyaslandığında pooled F1@80 `+0.002070`, pooled MCC@80 `+0.012224`, specificity `+0.010152`, FP `-10`, FN `-5` olur. Bu aday `22.25` öncesi en güçlü dengeli aday olarak korunur.

`04.06.2026-21.26_error_region_mcc_specificity`, `20.41_error_region_conditional_combo` üstünde KANSER ve MASTER için error-region uncertainty overlay kullanır; CFTR değişmez, PAH pratikte `20.41` ile aynı kalır. `20.41`e göre pooled F1@80 `+0.000251`, pooled MCC@80 `+0.006743`, specificity `+0.020305` artar; FP `-20` azalır, FN `+11` artar. `19.57_master_constrained` ile kıyaslandığında pooled F1@80 `+0.001744`, pooled MCC@80 `+0.011314`, specificity `+0.012183`, FP `-12`, FN `-2` olur. Bu aday `21.45` öncesi en güçlü MCC/specificity adayı olarak korunur; yalnız FN minimizasyonu öncelikse `20.41` daha güvenli alternatiftir.

`04.06.2026-20.41_error_region_conditional_combo`, `19.57_master_constrained` üstünde MASTER ve PAH panelini değiştirir; CFTR ve KANSER kilitli kalır. MASTER bileşeni error-region meta blend, PAH bileşeni fold-safe categorical-missingness conditional threshold kullanır. Pooled F1@80 `+0.001492`, pooled MCC@80 `+0.004572`, macro MCC@80 `+0.004519` artar; toplam FN `-13` azalır, FP `+8` artar. MASTER specificity düşüşü `-0.010230`, pooled specificity düşüşü `-0.008122` olduğu için bu aday score-balanced ana alternatif olarak tutulur; specificity-first seçimde `19.57_master_constrained` hâlâ daha güvenlidir.

`04.06.2026-20.27_master_error_region_balanced`, `19.57_master_constrained` üstünde yalnız MASTER panelini değiştirir. Fold-safe error-region exploration koşusundaki `blend_0.50__extra_profile_label` adayını materyalize eder. MASTER F1@80 `+0.001787`, MCC@80 `+0.004411`, raw F1 `+0.001331`, raw MCC `+0.002630` artar; FN `-12` azalır, FP `+8` artar ve specificity `-0.010230` düşer. Bu aday score-balanced yedektir; specificity-first default olarak değil, final metrik ağırlığı F1/FN tarafına daha yakınsa değerlendirilecek alternatif olarak tutulur. Test-time kullanım için aynı meta düzeltici ayrıca full-fit biçimde eğitilmelidir.

`04.06.2026-20.41_conditional_thresholds`, model eğitmeden fold-safe conditional threshold araması yapar. PAH'ta `categorical_missing_rate__q50__score_first` adayı FN'yi `1 -> 0` indirir, FP'yi `39` seviyesinde tutar, specificity'i değiştirmez ve PAH F1@80 `+0.001607`, MCC@80 `+0.013666` artırır. MASTER için aynı conditional-threshold araması `19.57` referansını geçemedi.

`22.00`, lokal meta refinement sonrası dengeli genel referanstır. Yeni MASTER-constrained adayın dayandığı base run olarak korunur.

`21.35`, yeni model eğitimi değildir; `20.40` OOF olasılıklarını kullanarak 80/20 pozitif prior varsayımı altında panel bazlı threshold seçer. PAH FN-guarded karar koşusu sonrası PAH recall-safe referans olarak tutulur. Resmi skor yalnız pooled positive F1 olursa `20.40` score-first yedek aday olarak korunur.

`22.45`, `21.35` üstünde yalnız PAH panelini değiştirir. CFTR, KANSER ve MASTER tahminleri kilitli kalır; PAH olasılığı `current_21_35` ile eski bir CatBoost kaynağının `0.95/0.05` karışımıdır. PAH'ta F1@80 `0.925496 -> 0.925870`, MCC@80 `0.552512 -> 0.556597`, specificity `0.370968 -> 0.419355` olur; FP `39 -> 36`, FN `1 -> 4`. FN artışı PAH için fazla agresif olduğu için default değildir; specificity-heavy alternatif olarak saklanır.

`04.06.2026-16.01_pah_fn_guarded`, PAH için threshold-only, dar blend grid'i ve rank-normalized blend adaylarını `FN <= 2` default guardrail'iyle yeniden taradı. `FN <= 2` altında F1@80/MCC@80/specificity üçlüsünü birlikte iyileştiren aday bulunmadı. Karar: `keep_21_35_as_default`.

Preprocessing/model shortlist taraması: `analysis/alperen_03.06.2026-21.45`

Bu tarama mevcut CatBoost preprocessing adayları ile XGBoost, ExtraTrees ve RandomForest OOF kayıtlarını aynı F1-first/MCC-guarded kuralla yeniden skorladı. En iyi tekil aday CatBoost seed ensemble kaldı; ensemble operating point'i geçmediği için tekil model varsayılanı değiştirilmedi.

Preprocessing ablation suite: `analysis/alperen_04.06.2026-16.50_preprocessing_ablation`

Bu koşu missing-indicator, rank-normalized numeric feature, top-k feature selection ve benign-detector overlay adaylarını 5-fold CatBoost ile `21.35` referansına karşı taradı. Karar `keep_21_35_as_default`. PAH'ta bazı adaylar FP'yi `39 -> 35-37` bandına indirebildi, fakat FN `1 -> 11-18` bandına çıktığı ve F1@80/MCC@80 düştüğü için default yapılmadı.
