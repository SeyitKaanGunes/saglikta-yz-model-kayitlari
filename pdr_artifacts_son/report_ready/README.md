# PDR Report-Ready Artifact Pack

Bu klasör, rapora doğrudan konması önerilen küçük tablo ve görselleri içerir. Büyük CSV dosyaları `../tables/` altında hesap kanıtı olarak tutulur; rapora doğrudan eklenmemelidir.

## Önerilen Rapor Kullanımı

1. `tables/01_report_data_summary.csv`: Veri ve Yöntem bölümünde küçük veri özeti tablosu.
2. `figures/01_missingness_by_panel.png`: Veri analizi bölümünde eksik değer görseli.
3. `tables/02_report_selected_model_metrics.csv`: Bulgular bölümünde ana panel metrikleri.
4. `figures/03_confusion_matrices.png`: Bulgular bölümünde ana hata dağılımı.
5. `figures/02_model_comparison.png`: Model karşılaştırma veya ablation bölümünde.
6. `tables/03_report_model_comparison.csv`: Model karşılaştırma görselinin yanında küçük tablo.
7. `figures/04_feature_importance.png`: Açıklanabilirlik veya model davranışı bölümünde.

Opsiyonel: `figures/optional_pr_curves.png` yalnız yer kalırsa eklenmelidir. Threshold sweep görseli rapor ana gövdesine önerilmez; teknik ek kanıt olarak `../figures/` altında kalır.

## Ana Model Kararı

PDR ana model hattı: `ensemble/alperen_05.06.2026-00.58_registry_stack_fn0`.

Bu seçim, yanlış negatif sayısını artırmadan F1@80, MCC@80 ve specificity tarafında iyileşme sağladığı için ana model olarak tutulur. `00.02_fn2` ve `23.36` daha agresif alternatiflerdir; FN artırdıkları için ana model yapılmaz.


## Son Ek

Son normal-F1 panel metrikleri `tables/04_report_son_normal_f1_metrics.csv` içinde eklenmiştir. Train F1 Mean alanı OOF probability blend yapısında train-fold tahminleri kaydedilmediği için `NA` bırakılmıştır.


## Son Paket Ekleri

- `figures/05_son_model_comparison.png`
- `figures/06_son_confusion_matrices.png`
- `figures/07_son_pr_curves.png`
- `figures/08_son_threshold_sweep.png`
- `tables/04_report_son_normal_f1_metrics.csv`
