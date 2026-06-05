import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from train_baseline_catboost import (
    PANEL_ORDER,
    TARGET_TEST_COUNTS,
    weights_for_target_prevalence,
)


INPUT = Path("run9_blend_v2_v3_v6_v8/blend_oof_predictions.csv")
OUT_DIR = Path("run15_lockbox_v9_calibration")


def ece_score(y, prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(prob, bins) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    ece = 0.0
    for b in range(n_bins):
        idx = bin_ids == b
        if idx.sum() == 0:
            continue
        ece += idx.mean() * abs(y[idx].mean() - prob[idx].mean())
    return float(ece)


def build_target_weights(df):
    y = df["Label"].astype(int).values
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_panel = y[idx]

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)

        weights[idx] = weights_for_target_prevalence(y_panel, target_prev)

    return weights


def best_threshold(y, prob, sample_weight=None):
    best_t = 0.5
    best_f1 = -1.0

    for t in np.linspace(0.05, 0.95, 181):
        pred = (prob >= t).astype(int)
        f1 = f1_score(y, pred, sample_weight=sample_weight, zero_division=0)

        if f1 > best_f1:
            best_t = float(t)
            best_f1 = float(f1)

    return best_t, best_f1


def metric_dict(y, prob, pred, sample_weight=None):
    out = {
        "f1": float(f1_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "recall": float(recall_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred, sample_weight=sample_weight)),
        "brier": float(brier_score_loss(y, prob, sample_weight=sample_weight)),
        "ece": float(ece_score(y, prob)),
    }

    try:
        out["roc_auc"] = float(roc_auc_score(y, prob, sample_weight=sample_weight))
    except Exception:
        out["roc_auc"] = None

    try:
        out["pr_auc"] = float(average_precision_score(y, prob, sample_weight=sample_weight))
    except Exception:
        out["pr_auc"] = None

    return out


def fit_platt(tune_prob, tune_y):
    eps = 1e-6
    p = np.clip(tune_prob, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)

    model = LogisticRegression(solver="lbfgs")
    model.fit(logit, tune_y)
    return model


def apply_platt(model, prob):
    eps = 1e-6
    p = np.clip(prob, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    return model.predict_proba(logit)[:, 1]


def fit_isotonic(tune_prob, tune_y):
    model = IsotonicRegression(out_of_bounds="clip")
    model.fit(tune_prob, tune_y)
    return model


def apply_isotonic(model, prob):
    return model.predict(prob)


def calibrate_panelwise(tune_df, lock_df, method):
    calibrated_lock_parts = []
    thresholds = {}

    for panel in PANEL_ORDER:
        tune_p = tune_df[tune_df["Panel"] == panel].copy()
        lock_p = lock_df[lock_df["Panel"] == panel].copy()

        tune_y = tune_p["Label"].astype(int).values
        tune_prob = tune_p["blend_probability"].values
        lock_prob = lock_p["blend_probability"].values

        if method == "platt":
            model = fit_platt(tune_prob, tune_y)
            tune_cal = apply_platt(model, tune_prob)
            lock_cal = apply_platt(model, lock_prob)
        elif method == "isotonic":
            model = fit_isotonic(tune_prob, tune_y)
            tune_cal = apply_isotonic(model, tune_prob)
            lock_cal = apply_isotonic(model, lock_prob)
        else:
            raise ValueError(method)

        tune_tmp = tune_p.copy()
        tune_tmp["calibrated_probability"] = tune_cal

        weights = build_target_weights(tune_tmp)
        t, _ = best_threshold(
            tune_tmp["Label"].astype(int).values,
            tune_tmp["calibrated_probability"].values,
            sample_weight=weights,
        )

        thresholds[panel] = t

        lock_p["calibrated_probability"] = lock_cal
        lock_p["calibrated_threshold"] = t
        lock_p["calibrated_label"] = (lock_cal >= t).astype(int)

        calibrated_lock_parts.append(lock_p)

    return pd.concat(calibrated_lock_parts, ignore_index=True), thresholds


def evaluate_lock(lock_df, prob_col, pred_col, threshold_desc, method, seed, fold):
    y = lock_df["Label"].astype(int).values
    prob = lock_df[prob_col].values
    pred = lock_df[pred_col].astype(int).values
    weights = build_target_weights(lock_df)

    uw = metric_dict(y, prob, pred, sample_weight=None)
    ww = metric_dict(y, prob, pred, sample_weight=weights)

    row = {
        "seed": seed,
        "fold": fold,
        "method": method,
        "threshold_desc": threshold_desc,
        "rows": len(lock_df),

        "unweighted_f1": uw["f1"],
        "unweighted_mcc": uw["mcc"],
        "unweighted_brier": uw["brier"],
        "unweighted_ece": uw["ece"],
        "unweighted_roc_auc": uw["roc_auc"],
        "unweighted_pr_auc": uw["pr_auc"],

        "weighted_f1": ww["f1"],
        "weighted_mcc": ww["mcc"],
        "weighted_precision": ww["precision"],
        "weighted_recall": ww["recall"],
        "weighted_brier": ww["brier"],
        "weighted_ece": ww["ece"],
        "weighted_roc_auc": ww["roc_auc"],
        "weighted_pr_auc": ww["pr_auc"],
    }

    return row


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)

    required = ["Variant_ID", "Panel", "Label", "blend_probability", "blend_label", "threshold"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar: {missing}")

    groups = df["Variant_ID"].astype(str).values
    strat_y = df["Panel"].astype(str) + "_" + df["Label"].astype(str)

    seeds = [42, 2026, 777, 123, 999]
    n_splits = 3

    rows = []
    threshold_rows = []

    for seed in seeds:
        cv = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )

        for fold, (tune_idx, lock_idx) in enumerate(cv.split(df, strat_y, groups), start=1):
            tune_df = df.iloc[tune_idx].copy()
            lock_df = df.iloc[lock_idx].copy()

            # Current v9
            rows.append(
                evaluate_lock(
                    lock_df=lock_df,
                    prob_col="blend_probability",
                    pred_col="blend_label",
                    threshold_desc="current_panel_thresholds",
                    method="current_v9",
                    seed=seed,
                    fold=fold,
                )
            )

            # Platt
            platt_lock, platt_thresholds = calibrate_panelwise(tune_df, lock_df, method="platt")
            rows.append(
                evaluate_lock(
                    lock_df=platt_lock,
                    prob_col="calibrated_probability",
                    pred_col="calibrated_label",
                    threshold_desc="panel_tuned_after_platt",
                    method="panel_platt",
                    seed=seed,
                    fold=fold,
                )
            )

            for panel, t in platt_thresholds.items():
                threshold_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "method": "panel_platt",
                    "panel": panel,
                    "threshold": t,
                })

            # Isotonic
            iso_lock, iso_thresholds = calibrate_panelwise(tune_df, lock_df, method="isotonic")
            rows.append(
                evaluate_lock(
                    lock_df=iso_lock,
                    prob_col="calibrated_probability",
                    pred_col="calibrated_label",
                    threshold_desc="panel_tuned_after_isotonic",
                    method="panel_isotonic",
                    seed=seed,
                    fold=fold,
                )
            )

            for panel, t in iso_thresholds.items():
                threshold_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "method": "panel_isotonic",
                    "panel": panel,
                    "threshold": t,
                })

    results = pd.DataFrame(rows)
    thresholds = pd.DataFrame(threshold_rows)

    results.to_csv(OUT_DIR / "calibration_lockbox_results_long.csv", index=False)
    thresholds.to_csv(OUT_DIR / "calibration_thresholds_long.csv", index=False)

    summary = (
        results
        .groupby("method")
        .agg(
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
            weighted_mcc_mean=("weighted_mcc", "mean"),
            weighted_mcc_std=("weighted_mcc", "std"),
            weighted_brier_mean=("weighted_brier", "mean"),
            weighted_ece_mean=("weighted_ece", "mean"),
            unweighted_f1_mean=("unweighted_f1", "mean"),
            unweighted_mcc_mean=("unweighted_mcc", "mean"),
            unweighted_brier_mean=("unweighted_brier", "mean"),
            unweighted_ece_mean=("unweighted_ece", "mean"),
        )
        .reset_index()
        .sort_values(["weighted_f1_mean", "weighted_mcc_mean"], ascending=False)
    )

    summary.to_csv(OUT_DIR / "calibration_lockbox_summary.csv", index=False)

    threshold_summary = (
        thresholds
        .groupby(["method", "panel"])
        .agg(
            threshold_mean=("threshold", "mean"),
            threshold_std=("threshold", "std"),
            threshold_min=("threshold", "min"),
            threshold_max=("threshold", "max"),
        )
        .reset_index()
    )

    threshold_summary.to_csv(OUT_DIR / "calibration_threshold_summary.csv", index=False)

    print("\n=== CALIBRATION LOCKBOX SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== CALIBRATION THRESHOLD SUMMARY ===")
    print(threshold_summary.to_string(index=False))

    print("\nKaydedildi:")
    print(OUT_DIR / "calibration_lockbox_results_long.csv")
    print(OUT_DIR / "calibration_lockbox_summary.csv")
    print(OUT_DIR / "calibration_threshold_summary.csv")


if __name__ == "__main__":
    main()