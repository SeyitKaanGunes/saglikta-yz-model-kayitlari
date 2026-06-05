# Unified Score Lab Final Decision

## Ana Öneri

Ana dengeli aday: `unified_scoremax_te_panelweighted` seed `7`.

Bu aday eski `best_leaderboard_proxy` modelinin proxy skorunu geçmedi, fakat official-like MASTER F1/MCC ve KANSER guardrail tarafında daha güvenli durdu.

| aday | kullanım | proxy | official-like F1 | official-like MCC | panel mean F1 | KANSER F1 | karar |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `unified_scoremax_te_panelweighted` | dengeli ana aday | 0.8599 | 0.6009 | 0.5409 | 0.8266 | 0.8108 | ana rapor/robust aday |
| `random_unified_21_panel_feature_plus_te_all_labeled_dedup_d4` | proxy odaklı alternatif | 0.8646 | 0.5877 | 0.5191 | 0.8328 | 0.8000 | skor alternatifi |
| `random_unified_18_friend_panel_drop90_target_prevalence_weighted_all_d5` | official-like uzman | 0.8330 | 0.6196 | 0.5528 | 0.7678 | 0.7377 | diagnostic, KANSER riski |
| eski `best_leaderboard_proxy` | eski ana skor çıpası | 0.8672 | 0.5846 | 0.5116 | 0.8333 | 0.8000 | proxy hala en yüksek güvenli çıpa |

## Uygulama Notu

Arkadaş repo fikirleri doğrudan model kopyalama ile değil, bizim pipeline içinde yeniden denendi. Arkadaş repo modelleri lisans olmadığı için final teslim modeline alınmadı.

Yeni unified model `Variant_ID` ve `Label` feature kullanmıyor. Prediction smoke testleri single ve ensemble modda geçti.

