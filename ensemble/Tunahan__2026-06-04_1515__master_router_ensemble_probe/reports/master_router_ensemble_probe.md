# MASTER Router Ensemble Probe

Bu diagnostic mevcut MASTER official-like prediction pool uzerinde tekil model ve greedy probability-average ensemble arar.

## Best Single

- Model: `hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed404__final`
- Threshold: `0.770`
- F1/MCC/Precision/Recall/Specificity: `0.6486` / `0.5876` / `0.5882` / `0.7229` / `0.9160`

## Current MASTER Member

- Model: `hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed404__final`
- Threshold: `0.770`
- F1/MCC/Precision/Recall/Specificity: `0.6486` / `0.5876` / `0.5882` / `0.7229` / `0.9160`

## Best Greedy Ensemble

- Member count: `1`
- Threshold: `0.770`
- F1/MCC/Precision/Recall/Specificity: `0.6486` / `0.5876` / `0.5882` / `0.7229` / `0.9160`
- Members: `hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed404__final`

## Decision

Multi-member MASTER averaging did not produce a clear improvement over the current selected MASTER member. Current MASTER member remains preferred.
