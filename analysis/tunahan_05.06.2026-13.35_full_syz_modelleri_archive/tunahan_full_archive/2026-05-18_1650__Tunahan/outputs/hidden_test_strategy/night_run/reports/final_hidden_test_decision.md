# Final Hidden Test Decision

## Karar

Bu tur eski proxy çıpasını geçti, fakat strict dengeli hedefleri aynı anda geçen aday üretmedi.

Ana skor/proxy adayı: `hidden_proxy_guard_scoremax_d5_l236` seed `7`.

| aday | proxy | official-like F1 | official-like MCC | official-like precision | panel mean | KANSER | durum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `hidden_proxy_guard_scoremax_d5_l236` seed `7` | 0.8684 | 0.5888 | 0.5216 | 0.4809 | 0.8397 | 0.8108 | proxy adayı |
| `hidden_random_39_score_max_stats_hard_negative_reweighted_all_d5` seed `7` | 0.8712 | 0.5455 | 0.4659 | 0.4524 | 0.8436 | 0.7928 | diagnostic, KANSER altı |
| `hidden_proxy_guard_scoremax_d4_l224` seed `404` | 0.8453 | 0.6289 | 0.5651 | 0.5496 | 0.7973 | 0.7119 | diagnostic, KANSER riski |
| `unified_scoremax_te_panelweighted` seed `7` | 0.8599 | 0.6009 | 0.5409 | n/a | 0.8266 | 0.8108 | robust aday |
| eski `best_leaderboard_proxy` | 0.8672 | 0.5846 | 0.5116 | n/a | 0.8333 | 0.8000 | eski proxy çıpası |

## Öneri

Hidden testte skor riski alınacaksa `hidden_proxy_guard_scoremax_d5_l236` yeni skor adayıdır; eski proxy liderinden proxy, official-like F1/MCC ve KANSER tarafında az da olsa daha iyi görünüyor.

Rapor/jüri savunusunda ana teknik çizgi yine `unified_scoremax_te_panelweighted` olmalıdır; çünkü official-like ve KANSER dengesi daha temizdir.

Official-like F1'i çok yükselten adaylar KANSER'i ciddi düşürdüğü için final ana aday yapılmamalıdır.

## Smoke ve Leakage

Single ve ensemble prediction smoke geçti. Export edilen schema'larda `Variant_ID` ve `Label` feature listesine girmedi.

