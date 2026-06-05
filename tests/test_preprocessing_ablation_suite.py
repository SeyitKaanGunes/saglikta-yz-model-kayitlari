from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from run_preprocessing_ablation_suite import (  # noqa: E402
    add_rank_numeric_features,
    benign_oversample_training,
    choose_pah_decision,
)


def test_rank_numeric_features_are_fitted_on_train_distribution() -> None:
    train = pd.DataFrame({"num": [10.0, 20.0, 30.0, np.nan], "cat": ["a", "b", "a", "b"]})
    valid = pd.DataFrame({"num": [5.0, 20.0, 35.0, np.nan], "cat": ["a", "a", "b", "b"]})

    train_ranked, valid_ranked = add_rank_numeric_features(train, valid)

    assert "num__rank" in train_ranked.columns
    assert "cat__rank" not in train_ranked.columns
    np.testing.assert_allclose(train_ranked["num__rank"], [1 / 3, 2 / 3, 1.0, np.nan], equal_nan=True)
    np.testing.assert_allclose(valid_ranked["num__rank"], [0.0, 2 / 3, 1.0, np.nan], equal_nan=True)


def test_choose_pah_decision_rejects_specificity_gain_when_fn_guardrail_fails() -> None:
    candidates = pd.DataFrame(
        [
            {
                "variant": "baseline_21_35",
                "panel": "pah",
                "f1_prior_80": 0.9250,
                "mcc_prior_80": 0.5520,
                "specificity": 0.3710,
                "fn": 1,
                "fp": 39,
            },
            {
                "variant": "specificity_heavy",
                "panel": "pah",
                "f1_prior_80": 0.9260,
                "mcc_prior_80": 0.5560,
                "specificity": 0.4190,
                "fn": 4,
                "fp": 36,
            },
        ]
    )

    decision = choose_pah_decision(candidates)

    assert decision["recommendation"] == "keep_21_35_as_default"
    assert decision["recall_safe_default"] == "baseline_21_35"
    assert decision["specificity_heavy_alternative"] == "specificity_heavy"


def test_benign_oversample_training_is_fold_local_and_deterministic() -> None:
    X = pd.DataFrame({"feature": [1, 2, 3, 4, 5]})
    y = np.array([1, 0, 1, 0, 1])

    X_aug, y_aug = benign_oversample_training(X, y, factor=2.0, seed=7)
    X_aug_again, y_aug_again = benign_oversample_training(X, y, factor=2.0, seed=7)

    assert len(X_aug) == 7
    assert int((y_aug == 0).sum()) == 4
    assert int((y_aug == 1).sum()) == 3
    pd.testing.assert_frame_equal(X_aug, X_aug_again)
    np.testing.assert_array_equal(y_aug, y_aug_again)
