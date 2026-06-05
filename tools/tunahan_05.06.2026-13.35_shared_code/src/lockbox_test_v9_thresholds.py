import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)

from train_baseline_catboost import (
    PANEL_ORDER,
    TARGET_TEST_COUNTS,
    weights_for_target_prevalence,
)


INPUT = Path("run9_blend_v2_v3_v6_v8/blend_oof_predictions.csv")
OUT_DIR = Path("run10_lockbox_v9")


def safe_metric_dict(y, probs, pred, sample_weight=None):
    out = {
        "f1": float(f1_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "recall": float(recall_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred, sample_weight=sample_weight)),
    }

    try:
        out["roc_auc"] = float(roc_auc_score(y, probs, sample_weight=sample_weight))
    except Exception:
        out["roc_auc"] = None

    try:
        out["pr_auc"] = float(average_precision_score(y, probs, sample_weight=sample_weight))
    except Exception:
        out["pr_auc"] = None

    return out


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


def best_threshold(y, probs, sample_weight=None):
    best_t = 0.5
    best_f1 = -1.0

    for t in np.linspace(0.05, 0.95, 181):
        pred = (probs >= t).astype(int)
        f1 = f1_score(y, pred, sample_weight=sample_weight, zero_division=0)

        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)

    return best_t, best_f1


def tune_global_threshold(tune_df, weighted=True):
    y = tune_df["Label"].astype(int).values
    probs = tune_df["blend_probability"].values
    weights = build_target_weights(tune_df) if weighted else None

    t, f1 = best_threshold(y, probs, sample_weight=weights)
    return t


def tune_panel_thresholds(tune_df, weighted=True):
    thresholds = {}

    for panel in PANEL_ORDER:
        p = tune_df[tune_df["Panel"] == panel].copy()

        y = p["Label"].astype(int).values
        probs = p["blend_probability"].values

        if weighted:
            weights = build_target_weights(p)
        else:
            weights = None

        t, f1 = best_threshold(y, probs, sample_weight=weights)
        thresholds[panel] = t

    return thresholds


def apply_method(lock_df, method_name, global_threshold=None, panel_thresholds=None):
    df = lock_df.copy()

    if method_name == "current_v9":
        pred = (df["blend_probability"] >= df["threshold"]).astype(int).values

    elif method_name == "global_tuned_weighted":
        pred = (df["blend_probability"] >= global_threshold).astype(int).values

    elif method_name in ["panel_tuned_weighted", "panel_tuned_unweighted"]:
        preds = []
        for _, row in df.iterrows():
            panel = row["Panel"]
            t = panel_thresholds[panel]
            preds.append(int(row["blend_probability"] >= t))
        pred = np.array(preds)

    else:
        raise ValueError(f"Bilinmeyen method: {method_name}")

    y = df["Label"].astype(int).values
    probs = df["blend_probability"].values
    weights = build_target_weights(df)

    unweighted = safe_metric_dict(y, probs, pred, sample_weight=None)
    weighted = safe_metric_dict(y, probs, pred, sample_weight=weights)

    return unweighted, weighted


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)

    required = [
        "Variant_ID",
        "Panel",
        "Label",
        "blend_probability",
        "threshold",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar: {missing}")

    # Aynı Variant_ID farklı panellerde varsa aynı split tarafında kalsın.
    groups = df["Variant_ID"].astype(str).values

    # Stratification için panel + label birlikte kullanıyoruz.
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

            # 1) Mevcut v9 threshold
            uw, ww = apply_method(lock_df, "current_v9")
            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "current_v9",
                "lock_rows": len(lock_df),
                "unweighted_f1": uw["f1"],
                "unweighted_mcc": uw["mcc"],
                "weighted_f1": ww["f1"],
                "weighted_mcc": ww["mcc"],
                "weighted_precision": ww["precision"],
                "weighted_recall": ww["recall"],
            })

            # 2) Tuning tarafında tek global threshold seç, lockbox'ta dene
            global_t = tune_global_threshold(tune_df, weighted=True)
            uw, ww = apply_method(
                lock_df,
                "global_tuned_weighted",
                global_threshold=global_t,
            )
            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "global_tuned_weighted",
                "lock_rows": len(lock_df),
                "unweighted_f1": uw["f1"],
                "unweighted_mcc": uw["mcc"],
                "weighted_f1": ww["f1"],
                "weighted_mcc": ww["mcc"],
                "weighted_precision": ww["precision"],
                "weighted_recall": ww["recall"],
            })
            threshold_rows.append({
                "seed": seed,
                "fold": fold,
                "method": "global_tuned_weighted",
                "panel": "GLOBAL",
                "threshold": global_t,
            })

            # 3) Panel bazlı weighted threshold seç, lockbox'ta dene
            panel_ts_weighted = tune_panel_thresholds(tune_df, weighted=True)
            uw, ww = apply_method(
                lock_df,
                "panel_tuned_weighted",
                panel_thresholds=panel_ts_weighted,
            )
            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "panel_tuned_weighted",
                "lock_rows": len(lock_df),
                "unweighted_f1": uw["f1"],
                "unweighted_mcc": uw["mcc"],
                "weighted_f1": ww["f1"],
                "weighted_mcc": ww["mcc"],
                "weighted_precision": ww["precision"],
                "weighted_recall": ww["recall"],
            })
            for panel, t in panel_ts_weighted.items():
                threshold_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "method": "panel_tuned_weighted",
                    "panel": panel,
                    "threshold": t,
                })

            # 4) Panel bazlı unweighted F1 threshold seç, lockbox'ta dene
            panel_ts_unweighted = tune_panel_thresholds(tune_df, weighted=False)
            uw, ww = apply_method(
                lock_df,
                "panel_tuned_unweighted",
                panel_thresholds=panel_ts_unweighted,
            )
            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "panel_tuned_unweighted",
                "lock_rows": len(lock_df),
                "unweighted_f1": uw["f1"],
                "unweighted_mcc": uw["mcc"],
                "weighted_f1": ww["f1"],
                "weighted_mcc": ww["mcc"],
                "weighted_precision": ww["precision"],
                "weighted_recall": ww["recall"],
            })
            for panel, t in panel_ts_unweighted.items():
                threshold_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "method": "panel_tuned_unweighted",
                    "panel": panel,
                    "threshold": t,
                })

    results = pd.DataFrame(rows)
    thresholds = pd.DataFrame(threshold_rows)

    results.to_csv(OUT_DIR / "lockbox_results_long.csv", index=False)
    thresholds.to_csv(OUT_DIR / "chosen_thresholds_long.csv", index=False)

    summary = (
        results
        .groupby("method")
        .agg(
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
            weighted_mcc_mean=("weighted_mcc", "mean"),
            weighted_mcc_std=("weighted_mcc", "std"),
            unweighted_f1_mean=("unweighted_f1", "mean"),
            unweighted_f1_std=("unweighted_f1", "std"),
            unweighted_mcc_mean=("unweighted_mcc", "mean"),
            unweighted_mcc_std=("unweighted_mcc", "std"),
            weighted_precision_mean=("weighted_precision", "mean"),
            weighted_recall_mean=("weighted_recall", "mean"),
        )
        .reset_index()
        .sort_values(["weighted_f1_mean", "weighted_mcc_mean"], ascending=False)
    )

    summary.to_csv(OUT_DIR / "lockbox_summary.csv", index=False)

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
    threshold_summary.to_csv(OUT_DIR / "threshold_summary.csv", index=False)

    print("\n=== LOCKBOX SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== THRESHOLD SUMMARY ===")
    print(threshold_summary.to_string(index=False))

    print("\nKaydedilen dosyalar:")
    print(OUT_DIR / "lockbox_results_long.csv")
    print(OUT_DIR / "chosen_thresholds_long.csv")
    print(OUT_DIR / "lockbox_summary.csv")
    print(OUT_DIR / "threshold_summary.csv")


if __name__ == "__main__":
    main()