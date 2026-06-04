from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from search_master_constrained_experiments import (  # noqa: E402
    apply_uncertain_band_overlay,
    choose_master_decision,
)


def test_uncertain_band_overlay_only_changes_band_rows() -> None:
    reference = np.array([0.20, 0.40, 0.55, 0.80])
    source = np.array([0.90, 0.90, 0.10, 0.10])

    blended = apply_uncertain_band_overlay(
        reference,
        source,
        lower=0.35,
        upper=0.65,
        weight=0.50,
    )

    np.testing.assert_allclose(blended, [0.20, 0.65, 0.325, 0.80])


def test_choose_master_decision_rejects_fp_gain_with_too_much_fn_cost() -> None:
    candidates = pd.DataFrame(
        [
            {
                "candidate": "reference_22_00",
                "strategy": "guarded",
                "f1_prior_80": 0.9180,
                "mcc_prior_80": 0.5600,
                "specificity": 0.5430,
                "fp": 357,
                "fn": 108,
            },
            {
                "candidate": "fp_heavy",
                "strategy": "guarded",
                "f1_prior_80": 0.9190,
                "mcc_prior_80": 0.5610,
                "specificity": 0.5900,
                "fp": 320,
                "fn": 135,
            },
        ]
    )

    decision = choose_master_decision(candidates, baseline_candidate="reference_22_00")

    assert decision["recommendation"] == "keep_reference_22_00"
    assert decision["selected_candidate"] == "reference_22_00"
    assert decision["specificity_heavy_alternative"] == "fp_heavy"


def test_choose_master_decision_promotes_guarded_mcc_gain() -> None:
    candidates = pd.DataFrame(
        [
            {
                "candidate": "reference_22_00",
                "strategy": "guarded",
                "f1_prior_80": 0.9180,
                "mcc_prior_80": 0.5600,
                "specificity": 0.5430,
                "fp": 357,
                "fn": 108,
            },
            {
                "candidate": "better_guarded",
                "strategy": "guarded",
                "f1_prior_80": 0.9175,
                "mcc_prior_80": 0.5660,
                "specificity": 0.5650,
                "fp": 340,
                "fn": 116,
            },
        ]
    )

    decision = choose_master_decision(candidates, baseline_candidate="reference_22_00")

    assert decision["recommendation"] == "promote_master_candidate"
    assert decision["selected_candidate"] == "better_guarded"
