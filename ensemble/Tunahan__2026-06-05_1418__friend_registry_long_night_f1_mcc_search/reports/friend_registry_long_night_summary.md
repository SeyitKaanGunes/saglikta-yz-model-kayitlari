# Friend Registry Long Night F1-MCC Search

## Baseline context

- Primary score baseline is the friend registry/current-default line, not the older Tunahan hidden-stress router.
- Frozen/current default macro F1@80 / MCC@80: `0.938020 / 0.666123`.
- Frozen/current default pooled F1@80 / MCC@80: `0.919559 / 0.566795`.
- Tunahan guarded router remains a hidden-stress crosscheck, not the main score baseline.

## Run result

- Best candidate: `blend__base_4b98a17b78__partner_5c87429002__w0.65__rank_average`
- Status: `beats_frozen_baseline`
- Candidate recipe: `{'candidate_id': 'blend__base_4b98a17b78__partner_5c87429002__w0.65__rank_average', 'mode': 'rank_average', 'sources': '["ensemble_alperen_05.06.2026-00.58_registry_stack_fn0__blend_y_prob__6dfa0809fe", "analysis_alperen_05.06.2026-00.02_registry_stack_logreg_fn2_registry_stacking_exploration__blend_y_prob__0c0f101bb9"]', 'weights': '[0.35, 0.65]'}`
- Holdout macro F1@80 / MCC@80: `0.940654 / 0.685744`
- Holdout pooled F1@80 / MCC@80: `0.919983 / 0.575552`

## Decision

A candidate passed the frozen baseline rule and can be promoted for deeper hidden-stress review.

## Files

- `metrics/friend_registry_inventory.csv`
- `metrics/unified_frozen_holdout_rescore.csv`
- `metrics/blend_search_dev_holdout.csv`
- `metrics/panel_router_ablation.csv`
- `metrics/error_region_guard_ablation.csv`
- `metrics/hidden_stress_crosscheck.csv`
- `metrics/final_decision_table.csv`
- `manifests/final_friend_registry_router.json`
- `predictions/selected_candidate_all_oof_predictions.csv`
- `predictions/selected_candidate_dev_predictions.csv`
- `predictions/selected_candidate_frozen_holdout_predictions.csv`

## Inventory

- Loaded candidate probability columns: `517`
- Scored candidate variants including blends/routers/guards: `866`
