# Tunahan / Atakan aktarim indeksi

Bu aktarim 05.06.2026 tarihinde Tunahan tarafinda hazirlanan model arsivi, Atakan repo snapshot'i ve ortak skor artirma calismalarini bu repo formatina tasimak icin yapildi.

## Nereye ne eklendi

- `catboost/`: Tunahan'in CatBoost tekil adaylari ve onceki arsivde tutulan Seyit CatBoost referans paketleri.
- `ensemble/`: Tunahan panel-router, guarded-router, MASTER guard, PAH blend ve Atakan v37 targeted MASTER guard paketleri.
- `analysis/tunahan_05.06.2026-13.35_full_syz_modelleri_archive/`: Eski `SYZ-Modelleri` arsivinin tam calisma mirror'i.
- `analysis/atakan_05.06.2026-13.35_saglikta_yz_repo_snapshot/`: Atakan'in `saglikta-yz` repo snapshot'i; `.git`, cache ve pyc dosyalari haric tutuldu.
- `analysis/tunahan_05.06.2026-13.35_registry_docs/`: Eski arsivin README, CURRENT_BEST, TRANSFER_NOTE ve requirements kayitlari.
- `tools/tunahan_05.06.2026-13.35_shared_code/`: Tunahan tarafinda uretilen ortak script ve prediction araclari.

## Son bilinen en guclu Tunahan adayi

`ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/`

Yerel projeksiyon:

| Aday | Macro F1 | Macro MCC |
| --- | ---: | ---: |
| current_router | 0.8275 | 0.7300 |
| master_guarded_router | 0.8360 | 0.7404 |
| pah_blend_router | 0.8289 | 0.7322 |
| master_guard_plus_pah_blend | 0.8374 | 0.7426 |

Detayli durum icin:

- `analysis/tunahan_05.06.2026-13.35_registry_docs/CURRENT_BEST.md`
- `ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/reports/master_guard_pah_blend_summary.md`

## Notlar

- Ham egitim CSV'leri bu aktarimin parcasi olarak repo kokunden alinmadi.
- Model artefaktlari, schema, manifest, metrik, prediction smoke ve analiz ciktilari korunarak tasindi.
- `Variant_ID` ve `Label` leakage kontrolleri eski arsivde ilgili `leakage_schema_check.csv` dosyalariyla duruyor.
