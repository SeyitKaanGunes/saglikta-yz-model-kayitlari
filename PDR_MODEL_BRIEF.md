# PDR Model Brief: Panel Bazlı Ana Model Hattı

Bu dosya PDR raporunu yazacak kişi için hazırlanmış kısa teknik karar notudur. Amaç, seçilen ana model hattını, önişleme yaklaşımını, validasyon mantığını, metrikleri ve alternatif modellerin neden ana seçim yapılmadığını tek yerde açıklamaktır.

## 1. Kısa Karar

PDR raporunda ana model hattı olarak şu kayıt kullanılacaktır:

`ensemble/alperen_05.06.2026-00.58_registry_stack_fn0`

Bu seçim tek bir genel model olarak anlatılmamalıdır. Yarışma yapısına uygun anlatım şudur:

> MASTER, KANSER, PAH ve CFTR veri setleri ayrı sınıflandırma problemleri olarak ele alınmış; her panel için ayrı operating point ve eşik seçimi yapılmıştır. Ana model hattı, CatBoost tabanlı panel modellerinden gelen tahminleri fold-safe registry-stacking ve panel bazlı threshold optimizasyonu ile iyileştiren dört panelli bir modelleme hattıdır.

Ana neden:

- Patojenik sınıf odaklı F1 yüksek kalır.
- MCC ve specificity iyileşir.
- Yanlış negatif sayısı artmaz.
- MASTER ve KANSER tarafında hata düzeltmesi yapar.
- PAH ve CFTR tarafında riskli oynama yapmadan mevcut güvenli operating point korunur.

## 2. Arkadaşın Repoda Nerelere Bakmalı?

Önce güncel kayıt reposunu çekmeli:

```powershell
git pull origin main
```

Ana dosyalar:

- Ana model: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0/`
- Ana model notu: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0/experiment_notes.md`
- Ana metrikler: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0/results_summary.csv`
- Önceki adayla fark: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0/comparison_to_22_25.csv`
- Panel kararları: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0/panel_decisions.csv`
- Seçilen tahminler: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0/selected_blend_predictions.csv`
- Model parametreleri: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0/model_params.json`

Destekleyici baseline ve karşılaştırmalar:

- Paketlenebilir CatBoost baseline: `catboost/alperen_03.06.2026-01.00/`
- En güçlü tekil CatBoost referansı: `catboost/seyitkaangunes_03.06.2026-20.32/`
- Dengeli MCC/specificity alternatifi: `ensemble/alperen_05.06.2026-00.02_registry_stack_fn2/`
- Specificity-heavy alternatif: `analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration/`
- Deployable challenger: `ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/`

## 3. Veri Yapısı ve Problem Tanımı

Resmi yarışma verisi dört ayrı dosyadan oluşur:

- `MASTER`
- `KANSER`
- `PAH`
- `CFTR`

Her dosya aynı anonim kolon yapısını kullanır:

- `Variant_ID`: kimlik/audit kolonu
- `AL_*`: sayısal anonim özellikler
- `CAT_*`: kategorik anonim özellikler
- `EK_*`: ek sayısal özellikler
- `AA_*`: amino asit/değişim bağlamını temsil eden kategorik özellikler
- `Label`: hedef değişken

Etiket anlamı:

- `1 = Patojenik`
- `0 = Benign`

Toplantı notlarına göre final değerlendirmede test dosyasının hangi gruba ait olduğu bilinecektir. Bu nedenle ayrıca “hangi panel?” seçen bir routing modeli gerekmemektedir. Her panel kendi modeli veya kendi operating point'i ile çalıştırılmalıdır.

## 4. Önişleme Stratejisi

Önişleme kararları PDR'de özellikle vurgulanmalıdır, çünkü veri anonim ve eksik değer oranı yüksektir.

Ana kurallar:

- `Variant_ID` model girdisi olarak kullanılmaz; yalnız satır takibi ve hata analizi için tutulur.
- `Label` hedef değişkendir, feature setine girmez.
- Eksik değerler `0` ile doldurulmaz. Toplantı notlarına göre `0` gerçek bir değer, missing ise ayrı bir durumdur.
- CatBoost tabanlı modeller missing değerleri native olarak işleyebildiği için ana model ailesi olarak uygundur.
- Kategorik kolonlar kategorik olarak, sayısal kolonlar sayısal olarak ele alınır.
- Veri setleri arasında global dedup yapılmaz. Aynı `Variant_ID`, farklı panel dosyasında farklı anlam taşıyabilir.
- Her panel ayrı bağlamda değerlendirilir; MASTER, KANSER, PAH ve CFTR tek bir havuzda eritilmez.

Rapor cümlesi olarak kullanılabilecek ifade:

> Veri ön işleme sürecinde kimlik ve hedef kolonları model girdisinden ayrılmış, eksik değerler sıfır ile eşitlenmemiş ve panel dosyaları kendi bağlamlarında korunmuştur. Bu tercih, anonim varyant profillerinde eksiklik örüntüsünün model için bilgi taşıyabilmesi ve aynı varyant kimliğinin farklı panel bağlamlarında farklı özellik anlamı kazanabilmesi nedeniyle yapılmıştır.

## 5. Model Hattı Nasıl Çalışıyor?

Ana model hattı iki katmanlı düşünülmelidir.

Birinci katman:

- Panel bazlı CatBoost ağırlıklı modeller ve önceki güçlü ensemble/threshold adayları kullanılır.
- CatBoost seçilmesinin nedeni, anonim tabular veride missing değer ve kategorik kolonlarla doğrudan çalışabilmesidir.
- Bu katman PDR'de “ana öğrenici model ailesi” olarak anlatılmalıdır.

İkinci katman:

- `00.58_fn0`, registry içinde daha önce üretilmiş tahmin kaynaklarını fold-safe biçimde yeniden değerlendirir.
- 114 kaynak dosya taranmış, notlarda 109 kullanılabilir registry tahmin kaynağı raporlanmıştır.
- Her panel için 56 logistic meta konfigürasyonu denenmiştir.
- Ana meta model ailesi logistic regression tabanlıdır.
- Birincil prior `0.8` patojenik sınıf varsayımıdır; ayrıca `0.7`, `0.8`, `0.9` prior metrikleri izlenmiştir.
- Aday seçimi sırasında `FN_delta <= 0` guardrail uygulanmıştır. Yani yeni adayın yanlış negatif sayısını artırmasına izin verilmemiştir.

Seçilen panel kararları:

| Panel | Seçim | Açıklama |
|---|---|---|
| MASTER | registry-stacking adayı | MASTER üzerinde FP azaltır, FN artırmaz |
| KANSER | registry-stacking adayı | KANSER üzerinde FP azaltır, FN artırmaz |
| PAH | reference current | PAH'ta FN riski nedeniyle mevcut recall-safe seçim korunur |
| CFTR | reference current | Küçük panelde gereksiz oynaklık yaratmamak için mevcut seçim korunur |

MASTER seçilen aday:

`logreg__rank_logit__balanced__C-3.0_random_state-42__overlay_0.43_0.57_0.50`

KANSER seçilen aday:

`logreg__raw__none__C-0.01_random_state-42__overlay_0.40_0.60_0.25`

## 6. Ana Metrikler

Bu metrikler iç validasyon ve OOF/fold tabanlı model karşılaştırmasıdır. Resmi hidden test skoru olarak yazılmamalıdır.

### 6.1 Panel Bazlı Sonuçlar

| Panel | Threshold | F1 | MCC | Precision | Recall | Specificity | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MASTER | 0.3335 | 0.9020 | 0.5919 | 0.8631 | 0.9446 | 0.5882 | 0.9227 | 0.5786 | 322 | 119 |
| KANSER | 0.3910 | 0.9355 | 0.7789 | 0.9000 | 0.9739 | 0.7583 | 0.9575 | 0.7751 | 29 | 7 |
| PAH | 0.0000 | 0.9408 | 0.5740 | 0.8883 | 1.0000 | 0.3710 | 0.9271 | 0.5662 | 39 | 0 |
| CFTR | 0.5214 | 0.9551 | 0.7746 | 0.9659 | 0.9444 | 0.8571 | 0.9539 | 0.7793 | 3 | 5 |

PAH için artifact içinde threshold `0.0000` görünür. Bu değer raporda “her veri için evrensel eşik” gibi anlatılmamalıdır. PAH için bu, yanlış negatifleri sıfırda tutmayı önceleyen recall-safe operating point olarak yorumlanmalıdır.

### 6.2 Eşit Ağırlıklı ve Pooled Özet

| Scope | F1 | MCC | Precision | Recall | Specificity | F1@80 | MCC@80 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro, panel eşit | 0.9333 | 0.6799 | 0.9043 | 0.9657 | 0.6437 | 0.9403 | 0.6748 | 393 | 131 |
| Pooled, tüm satırlar | 0.9111 | 0.6191 | 0.8724 | 0.9535 | 0.6010 | 0.9288 | 0.6090 | 393 | 131 |

PDR için öncelikli tablo panel bazlı tablo olmalıdır. Eşit ağırlıklı özet sadece dört panelin ortak karar özeti olarak verilmelidir.

## 7. Önceki Ana Adaya Göre Kazanç

Karşılaştırma referansı:

`ensemble/alperen_04.06.2026-22.25_second_order_kanser_overlay`

`00.58_fn0` bu referansa göre küçük ama temiz bir iyileştirme sağlar.

| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro | +0.000460 | +0.003001 | +0.000719 | +0.003114 | +0.004002 | -7 | 0 |
| Pooled | +0.000803 | +0.005582 | +0.001080 | +0.005650 | +0.007107 | -7 | 0 |

Panel etkisi:

- MASTER: FP `-6`, FN değişmedi.
- KANSER: FP `-1`, FN değişmedi.
- PAH: değişmedi.
- CFTR: değişmedi.

Rapor cümlesi:

> Seçilen final operating point, önceki güçlü referansa kıyasla toplam yanlış pozitif sayısını azaltmış, yanlış negatif sayısını artırmamış ve F1@80 ile MCC@80 metriklerinde küçük fakat tutarlı iyileşme sağlamıştır.

## 8. Güvenilirlik ve Overfit Kontrolü

PDR'de bu modelin “büyük sıçrama” değil, kontrollü ve düşük riskli bir iyileştirme olduğu söylenmelidir.

Yapılan kontroller:

- `20` panel-fold üzerinde pseudo-hidden audit yapıldı.
- `00.58_fn0` için negatif F1@80 veya MCC@80 deltası oluşmadı.
- Yalnız `7` tahmin değişti.
- Bu `7` değişimin tamamı hata düzeltmesiydi.
- Yeni hata üretilmedi.
- Frozen pseudo-hidden holdout denemesinde `22.25` referansına göre kötüleşme görülmedi.
- Frozen holdout sonucu bağımsız lift kanıtı değil, no-degradation kanıtı olarak okunmalıdır.

Rapor cümlesi:

> Model seçimi yalnız en yüksek skora göre yapılmamış; yanlış negatif artışı, fold bazlı kırılganlık ve frozen holdout davranışı birlikte değerlendirilmiştir. Seçilen operating point, küçük fakat düşük riskli bir iyileştirme sağladığı için ana model hattı olarak korunmuştur.

## 9. Alternatifler Neden Ana Model Yapılmadı?

### 9.1 `ensemble/alperen_05.06.2026-00.02_registry_stack_fn2`

Bu aday MCC ve specificity tarafında daha agresiftir.

- Daha fazla FP azaltır.
- MCC/specificity tarafı biraz daha iyidir.
- Ancak FN `+3` artar.

PDR kararı:

- Ana model değil.
- Dengeli MCC/specificity alternatifi olarak raporlanabilir.

### 9.2 `analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration`

Bu aday specificity-heavy alternatiftir.

- FP azaltımı daha fazladır.
- Macro F1@80 ve MCC@80 yüksek görünür.
- Ancak FN `+9` artar.

PDR kararı:

- Ana model değil.
- “Daha agresif specificity stratejisi” olarak ablation tablosunda gösterilebilir.

### 9.3 `catboost/alperen_03.06.2026-01.00`

Bu paketlenebilir CatBoost baseline'dır.

- Dört panel için CatBoost 5-seed native-missing yaklaşımı kullanır.
- Final-fit `.cbm` dosyaları ve OOF tahminleri vardır.
- PDR'de baseline/model ailesi gerekçesi için değerlidir.
- Ancak ensemble operating point'i geçmez.

PDR kararı:

- Baseline olarak kullanılmalı.
- Ana final model olarak yazılmamalı.

### 9.4 `catboost/seyitkaangunes_03.06.2026-20.32`

Bu en güçlü tekil CatBoost referanslarından biridir.

- Macro F1@80: `0.9347`
- Macro MCC@80: `0.6374`

Current ensemble çizgisi:

- Macro F1@80: `0.9403`
- Macro MCC@80: `0.6748`

PDR kararı:

- Güçlü tekil model karşılaştırması olarak kullanılmalı.
- Ana ensemble hattını geçmediği için final seçim yapılmamalı.

### 9.5 Tunahan Combined Router Paketi

Paket:

`ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate`

Bu paket çalıştırılabilir/deployable challenger olarak değerlidir. İçinde CatBoost modelleri, schema dosyaları, manifest ve guard modeli vardır. Ancak projection metrikleri ile smoke metrikleri aynı karar zemininde değildir.

PDR kararı:

- Ana PDR modeli yapılmamalı.
- Deployable challenger veya final paketleme alternatifi olarak kısa anılabilir.
- Rapor ana skor tablosuna `00.58_fn0` ile aynı zemindeymiş gibi koyulmamalı.

## 10. PDR'de Nasıl Anlatılmalı?

Önerilen anlatı:

1. Dört panel ayrı problem olarak tanımlandı.
2. CatBoost missing-aware ana model ailesi olarak seçildi.
3. Baseline CatBoost ve tekil modeller denendi.
4. Daha sonra panel bazlı threshold/operating point ve registry-stacking ile iyileştirme yapıldı.
5. Aday seçimi yalnız F1'e göre değil, F1 + MCC + specificity + FP/FN dengesiyle yapıldı.
6. Patojenik sınıf pozitif sınıf kabul edildi.
7. PAH'ta FN artışı özel risk olduğu için recall-safe çizgi korundu.
8. `00.58_fn0`, yanlış negatif artırmadan iyileştirme sağladığı için ana model hattı seçildi.

Kullanılabilecek kısa paragraf:

> Nihai PDR model hattı, dört veri seti için ayrı operating point kullanan panel bazlı bir sınıflandırma sistemidir. CatBoost tabanlı missing-aware modeller ana öğrenici aile olarak kullanılmış; daha sonra mevcut model kayıtlarındaki OOF tahminleri fold-safe registry-stacking yaklaşımıyla değerlendirilmiştir. MASTER ve KANSER panellerinde logistic meta düzeltmeleri seçilmiş, PAH ve CFTR panellerinde ise yanlış negatif riskini artırmamak için mevcut güvenli operating point korunmuştur. Seçilen `00.58_fn0` hattı, önceki güçlü referansa göre yanlış negatif sayısını artırmadan toplam yanlış pozitif sayısını azaltmış ve F1@80 ile MCC@80 metriklerinde küçük ama tutarlı iyileşme sağlamıştır.

## 11. PDR'de Kaçınılması Gereken İfadeler

Şunlar yazılmamalı:

- “Resmi test skorunda bu sonucu aldık.”
- “Tek bir genel model kullanıldı.”
- “Tunahan paketi kesin daha iyi modeldir.”
- “PAH threshold 0 olduğu için model her zaman patojenik der.”
- “Eksik değerler sıfırla dolduruldu.”
- “Aynı Variant_ID kayıtları global duplicate olarak temizlendi.”

Doğru ifade biçimi:

- “İç validasyon/OOF sonuçları”
- “Panel bazlı model hattı”
- “Recall-safe operating point”
- “Fold-safe registry-stacking”
- “Yanlış negatif artışı olmayan aday”
- “Deployable challenger”

## 12. PDR İçin Minimum Tablo Seti

Rapor yazılırken en az şu tablolar kullanılmalıdır:

1. Veri seti özeti: satır sayısı, label dağılımı, missing oranı.
2. Model karşılaştırması: CatBoost baseline, en güçlü tekil CatBoost, `00.58_fn0`, `00.02_fn2`, `23.36`.
3. Panel bazlı ana metrikler: F1, MCC, precision, recall, specificity, F1@80, MCC@80, FP, FN.
4. Confusion matrix tablosu veya görseli.
5. Threshold/operating point tablosu.
6. Ablation tablosu: neden `00.02_fn2`, `23.36`, preprocessing/resampling ve Tunahan paketi ana model yapılmadı.

## 13. Son Karar Cümlesi

PDR için ana karar şu şekilde yazılabilir:

> PDR aşamasında ana model hattı olarak `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0` seçilmiştir. Bu seçim, en yüksek tekil skoru kovalamaktan çok, dört panelde patojenik F1'i koruyan, yanlış negatif sayısını artırmayan ve MCC/specificity tarafında ek kazanç sağlayan dengeli model seçimi yaklaşımına dayanmaktadır.
