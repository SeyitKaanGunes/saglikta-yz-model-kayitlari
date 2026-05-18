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
