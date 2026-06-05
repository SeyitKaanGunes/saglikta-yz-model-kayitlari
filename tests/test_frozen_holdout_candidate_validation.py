from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from run_frozen_holdout_candidate_validation import (  # noqa: E402
    assign_frozen_holdout,
    apply_thresholds,
    choose_default_decision,
    summarize_prediction_changes,
)


def test_assign_frozen_holdout_is_deterministic_and_stratified() -> None:
    rows = []
    for dataset in ["master", "pah"]:
        for label in [0, 1]:
            for idx in range(10):
                rows.append(
                    {
                        "dataset": dataset,
                        "fold": idx % 5,
                        "Variant_ID": f"{dataset}_{label}_{idx}",
                        "y_true": label,
                        "blend_y_prob": 0.1 + idx / 20,
                        "selected_threshold": 0.5,
                    }
                )
    frame = pd.DataFrame(rows)

    first = assign_frozen_holdout(frame, holdout_fraction=0.2, seed=123)
    second = assign_frozen_holdout(frame, holdout_fraction=0.2, seed=123)

    pd.testing.assert_series_equal(first["split"], second["split"])
    assert int(first["split"].eq("holdout").sum()) == 8
    counts = first[first["split"].eq("holdout")].groupby(["dataset", "y_true"]).size()
    assert counts.to_dict() == {("master", 0): 2, ("master", 1): 2, ("pah", 0): 2, ("pah", 1): 2}


def test_apply_thresholds_uses_dev_thresholds_for_holdout() -> None:
    holdout = pd.DataFrame(
        {
            "dataset": ["master", "master", "pah", "pah"],
            "fold": [1, 1, 1, 1],
            "Variant_ID": ["a", "b", "c", "d"],
            "y_true": [0, 1, 0, 1],
            "blend_y_prob": [0.40, 0.60, 0.40, 0.60],
            "selected_threshold": [0.50, 0.50, 0.50, 0.50],
        }
    )
    selected_thresholds = pd.DataFrame(
        {
            "dataset": ["master", "pah"],
            "strategy": ["f1_preserving_prior_mcc_guarded", "f1_preserving_prior_mcc_guarded"],
            "threshold": [0.55, 0.30],
        }
    )

    scored = apply_thresholds(holdout, selected_thresholds)

    assert scored["prior_aware_threshold"].tolist() == [0.55, 0.55, 0.30, 0.30]
    assert scored["prior_aware_y_pred"].tolist() == [0, 1, 1, 1]


def test_choose_default_decision_falls_back_when_current_hurts_holdout() -> None:
    rows = [
        {
            "phase": "holdout",
            "run": "reference",
            "scope": "pooled_all_rows",
            "f1_prior_80": 0.93,
            "mcc_prior_80": 0.60,
            "specificity": 0.60,
            "fp": 20,
            "fn": 5,
        },
        {
            "phase": "holdout",
            "run": "ensemble/alperen_05.06.2026-00.58_registry_stack_fn0",
            "scope": "pooled_all_rows",
            "f1_prior_80": 0.92,
            "mcc_prior_80": 0.58,
            "specificity": 0.58,
            "fp": 21,
            "fn": 7,
        },
    ]

    decision = choose_default_decision(
        pd.DataFrame(rows),
        current_default_run="ensemble/alperen_05.06.2026-00.58_registry_stack_fn0",
        reference_label="reference",
        primary_prior=0.80,
        max_f1_drop=0.002,
        max_mcc_drop=0.005,
        max_fn_delta=0,
    )

    assert decision["recommendation"] == "fallback_to_reference"
    assert decision["selected_default"] == "reference"


def test_summarize_prediction_changes_counts_fixed_and_new_errors() -> None:
    changes = pd.DataFrame(
        {
            "candidate_run": ["candidate", "candidate", "candidate"],
            "changed": [True, True, False],
            "change_type": ["fixed_error", "new_error", "unchanged"],
        }
    )

    summary = summarize_prediction_changes(changes)

    assert summary.to_dict("records") == [
        {
            "candidate_run": "candidate",
            "changed_prediction_count": 2,
            "fixed_error_count": 1,
            "new_error_count": 1,
            "error_flip_count": 0,
        }
    ]
