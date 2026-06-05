# Unified Score Lab

Bu klasör bizim tüm güçlü yerel denemeleri, rapor stratejisini ve arkadaş repo incelemesini tek yerden izlemek için üretildi.

## Güncel Çıpalar

- Ana skor modeli proxy: `0.8672`.
- Ana skor modeli official-like F1/MCC: `0.5846` / `0.5116`.
- Ana skor modeli KANSER F1: `0.8000`.
- Hard-negative official-like F1/MCC: `0.6009` / `0.5365`.
- Diagnostic high proxy: `0.8730`.
- Yeni unified balanced aday proxy: `0.8599`.
- Yeni unified balanced official-like F1/MCC: `0.6009` / `0.5409`.
- Yeni unified balanced KANSER F1: `0.8108`.
- Yeni unified en yüksek proxy: `0.8646`.
- Yeni unified en yüksek official-like F1/MCC: `0.6196` / `0.5528`.

## İçerik

- `models/`: seçili yerel model, schema ve threshold policy dosyaları.
- `metrics/`: birleşik skor matrisi, stress report, leakage check ve arkadaş repo metadata özeti.
- `reports/`: mevcut karar notları ve run summary dosyaları.
- `external_repo/`: arkadaş repo incelemesi ve metadata; final teslimde doğrudan kullanılmayan referanslar.
- `experiments/`: yeni geniş gece skor yükseltme denemeleri.

## Lisans Notu

Arkadaş repoda lisans dosyası yok. Bu yüzden dış repo modelleri ana teslim hattına dahil edilmeyecek; sadece fikir ve referans olarak tutulacak.

## Arkadaş Repo Metadata Özeti

| model | features | cats | panel_feature | license |
| --- | ---: | ---: | --- | --- |
| catboost_v2_drop90 | 356 | 13 | True | missing_license_reference_only |
| catboost_v3_sqrtbalanced_drop90 | 356 | 13 | True | missing_license_reference_only |
| catboost_v6_targetweighted_soft_depth5_drop90 | 356 | 13 | True | missing_license_reference_only |

## Yeniden Üretim

```bash
.venv/bin/python src/build_unified_score_lab.py --root . --output-dir outputs/unified_score_lab
.venv/bin/python src/unified_score_boost_experiments.py --data-root . --output-dir outputs/unified_score_lab/experiments/night_run_final --screen-configs 32 --screen-seeds 4 --final-top-configs 10 --final-seeds 8 --ensemble-pool-size 7
```
