# Score Max Acceptance Report

- Completed run: 18 screened CatBoost configs, 4 screen seeds, 6 finalist configs, 6 final seeds, 16 exported ensemble members.
- Previous best leaderboard proxy: `0.8637`.
- New best leaderboard proxy: `0.8672`.
- Best score-max checkpoint: `random_6_group_fill_flags_panel_weighted_all_labeled_d5`, seed `7`.
- Best checkpoint MASTER balanced F1: `0.9011`.
- Best checkpoint official-like MASTER F1/MCC: `0.5846` / `0.5116`.
- Best checkpoint panel no-overlap default mean F1: `0.8333`.
- Best checkpoint panel no-overlap F1: KANSER `0.8000`, PAH `0.8333`, CFTR `0.8667`.
- Best weighted ensemble leaderboard proxy: `0.8593`; useful as a smoother backup, but not the main score-max choice.
- Official-like guardrail: the new best seed checkpoint beats the prior robust official-like F1/MCC (`0.5263` / `0.4449`), while the averaged ensemble does not.
- Leakage check: `Variant_ID` and `Label` are absent from all exported schema feature lists.
- Prediction smoke tests passed for `best_leaderboard_proxy` and `ensemble_manifest.json`.
