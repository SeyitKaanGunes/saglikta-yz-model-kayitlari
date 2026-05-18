# Sağlıkta Yapay Zeka Model Kayıtları

Bu repo, yarışma modeli deneylerini standart klasör yapısıyla kaydetmek için oluşturuldu. Ham yarışma verileri repoya eklenmez.

Klasör standardı:

`<model_adi>/<yapan_kisi>_<yyyyMMdd_HHmmss>/`

Örnekler:

- `catboost/codex_20260518_132224/`
- `xgboost/seyit_20260518_153000/`
- `ensemble/ekip_20260519_101500/`

Her koşu klasöründe beklenen dosyalar:

- `experiment_notes.md`: ön işlemler, kullanılan feature grupları, model iyileştirmeleri ve yorumlar
- `model_params.json`: model parametreleri ve eğitim/validasyon ayarları
- `models/`: mümkünse model dosyaları
- `results_summary.csv`: özet sonuç dosyası
- Gerekirse fold tahminleri, feature importance ve ek analiz CSV'leri
