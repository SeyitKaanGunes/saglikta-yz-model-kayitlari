# SYZ Deney Arsivi Transfer Notu

Bu repo, arkadas reposundaki calisma duzenini ve Tunahan ile uretilen deney arsivlerini tek yerde toplamak icin hazirlandi.

## Icerik

- Arkadas reposundaki mevcut kaynak kodlari ve model artefaktlari
- `experiments/CURRENT_BEST.md` ile guncel en iyi adaylar
- `experiments/tunahan_full_archive/` altinda Tunahan deney arsivi
- Entegre taktik gece kosusu, hidden test stratejisi, score-max ve unified score lab ciktilari
- Model dosyalari, schema dosyalari, manifestler, metrik tablolar ve karar notlari

## Haric Tutulanlar

- `.git` gecmisi
- `.DS_Store`
- `__pycache__/`
- `*.pyc`
- Ham egitim/test veri dosyalari

## Push Hazirligi

Yeni GitHub reposu acildiktan sonra:

```bash
cd /Users/ytuna/Desktop/SYZ/external/syz-deney-arsivi-repo
git remote add origin <NEW_REPO_URL>
git push -u origin main
```

