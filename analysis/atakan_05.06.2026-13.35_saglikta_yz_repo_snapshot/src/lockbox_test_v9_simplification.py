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


V2_OOF = Path("run2_missing_experiments/v2_c_drop_90_missing/oof_predictions.csv")
V3_OOF = Path("run3_catboost_experiments/v3_05_sqrt_balanced/oof_predictions.csv")
V6_OOF = Path("run6_target_weighted/v6_04_target_weight_soft_depth5/oof_predictions.csv")
V8_OOF = Path("run8_sklearn_tree_models/v8_04_random_forest_balanced/oof_predictions.csv")

OUT_DIR = Path("run17_v9_simplification_lockbox")


CURRENT_V9_WEIGHTS = {
    "MASTER": {"v2": 0.20, "v3": 0.00, "v6": 0.75, "v8": 0.05},
    "KANSER": {"v2": 0.75, "v3": 0.00, "v6": 0.10, "v8": 0.15},
    "PAH": {"v2": 0.00, "v3": 0.00, "v6": 0.35, "v8": 0.65},
    "CFTR": {"v2": 0.75, "v3": 0.05, "v6": 0.05, "v8": 0.15},
}

CURRENT_V9_THRESHOLDS = {
    "MASTER": 0.585,
    "KANSER": 0.725,
    "PAH": 0.690,
    "CFTR": 0.570,
}


def normalize_weights(w):
    total = sum(w.values())
    if total <= 0:
        raise ValueError(f"Ağırlık toplamı geçersiz: {w}")
    return {k: v / total for k, v in w.items()}


def build_candidate_weights():
    candidates = {}

    # 1) Mevcut v9
    candidates["current_v9"] = CURRENT_V9_WEIGHTS

    # 2) v3 tamamen çıkarılsın
    no_v3 = {}
    for panel, w in CURRENT_V9_WEIGHTS.items():
        nw = dict(w)
        nw["v3"] = 0.0
        no_v3[panel] = normalize_weights(nw)
    candidates["remove_v3"] = no_v3

    # 3) v8 çıkarılsın
    no_v8 = {}
    for panel, w in CURRENT_V9_WEIGHTS.items():
        nw = dict(w)
        nw["v8"] = 0.0
        no_v8[panel] = normalize_weights(nw)
    candidates["remove_v8"] = no_v8

    # 4) 0.10 altındaki küçük ağırlıklar çıkarılsın
    drop_tiny = {}
    for panel, w in CURRENT_V9_WEIGHTS.items():
        nw = {k: (v if v >= 0.10 else 0.0) for k, v in w.items()}
        drop_tiny[panel] = normalize_weights(nw)
    candidates["drop_weights_below_0_10"] = drop_tiny

    # 5) Sadece en baskın model kalsın
    dominant = {}
    for panel, w in CURRENT_V9_WEIGHTS.items():
        best_model = max(w, key=w.get)
        dominant[panel] = {k: (1.0 if k == best_model else 0.0) for k in w}
    candidates["dominant_only"] = dominant

    return candidates


def load_data():
    key_cols = ["Variant_ID", "Panel", "Label"]

    v2 = pd.read_csv(V2_OOF)[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_v2"}
    )
    v3 = pd.read_csv(V3_OOF)[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_v3"}
    )
    v6 = pd.read_csv(V6_OOF)[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_v6"}
    )
    v8 = pd.read_csv(V8_OOF)[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_v8"}
    )

    df = v2.merge(v3, on=key_cols, how="inner")
    df = df.merge(v6, on=key_cols, how="inner")
    df = df.merge(v8, on=key_cols, how="inner")

    if len(df) != len(v2) or len(df) != len(v3) or len(df) != len(v6) or len(df) != len(v8):
        raise ValueError("OOF dosyaları birebir eşleşmedi.")

    return df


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


def blend_probability(df, weight_config):
    probs = np.zeros(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        w = weight_config[panel]

        probs[idx] = (
            w["v2"] * df.loc[idx, "prob_v2"].values
            + w["v3"] * df.loc[idx, "prob_v3"].values
            + w["v6"] * df.loc[idx, "prob_v6"].values
            + w["v8"] * df.loc[idx, "prob_v8"].values
        )

    return probs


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


def tune_panel_thresholds(tune_df, probs):
    thresholds = {}

    for panel in PANEL_ORDER:
        idx = tune_df["Panel"].astype(str).values == panel
        y = tune_df.loc[idx, "Label"].astype(int).values
        p = probs[idx]

        temp = tune_df.loc[idx].copy()
        weights = build_target_weights(temp)

        t, _ = best_threshold(y, p, sample_weight=weights)
        thresholds[panel] = t

    return thresholds


def apply_thresholds(df, probs, thresholds):
    pred = np.zeros(len(df), dtype=int)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        t = thresholds[panel]
        pred[idx] = (probs[idx] >= t).astype(int)

    return pred


def metric_dict(y, prob, pred, sample_weight=None):
    return {
        "f1": float(f1_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "recall": float(recall_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred, sample_weight=sample_weight)),
        "roc_auc": float(roc_auc_score(y, prob, sample_weight=sample_weight)),
        "pr_auc": float(average_precision_score(y, prob, sample_weight=sample_weight)),
    }


def evaluate(df, prob, pred):
    y = df["Label"].astype(int).values
    weights = build_target_weights(df)

    return {
        "unweighted": metric_dict(y, prob, pred, sample_weight=None),
        "weighted": metric_dict(y, prob, pred, sample_weight=weights),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    candidates = build_candidate_weights()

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

            for candidate_name, weight_config in candidates.items():
                tune_probs = blend_probability(tune_df, weight_config)
                lock_probs = blend_probability(lock_df, weight_config)

                # current_v9 için iki ölçüm yapıyoruz:
                # 1) fixed threshold
                # 2) tune edilen threshold
                if candidate_name == "current_v9":
                    fixed_pred = apply_thresholds(lock_df, lock_probs, CURRENT_V9_THRESHOLDS)
                    result = evaluate(lock_df, lock_probs, fixed_pred)

                    rows.append({
                        "seed": seed,
                        "fold": fold,
                        "method": "current_v9_fixed_thresholds",
                        "weighted_f1": result["weighted"]["f1"],
                        "weighted_mcc": result["weighted"]["mcc"],
                        "unweighted_f1": result["unweighted"]["f1"],
                        "unweighted_mcc": result["unweighted"]["mcc"],
                        "weighted_precision": result["weighted"]["precision"],
                        "weighted_recall": result["weighted"]["recall"],
                    })

                thresholds = tune_panel_thresholds(tune_df, tune_probs)
                lock_pred = apply_thresholds(lock_df, lock_probs, thresholds)
                result = evaluate(lock_df, lock_probs, lock_pred)

                rows.append({
                    "seed": seed,
                    "fold": fold,
                    "method": candidate_name + "_tuned_thresholds",
                    "weighted_f1": result["weighted"]["f1"],
                    "weighted_mcc": result["weighted"]["mcc"],
                    "unweighted_f1": result["unweighted"]["f1"],
                    "unweighted_mcc": result["unweighted"]["mcc"],
                    "weighted_precision": result["weighted"]["precision"],
                    "weighted_recall": result["weighted"]["recall"],
                })

                for panel, t in thresholds.items():
                    threshold_rows.append({
                        "seed": seed,
                        "fold": fold,
                        "method": candidate_name + "_tuned_thresholds",
                        "panel": panel,
                        "threshold": t,
                    })

    results = pd.DataFrame(rows)
    thresholds = pd.DataFrame(threshold_rows)

    results.to_csv(OUT_DIR / "simplification_lockbox_results_long.csv", index=False)
    thresholds.to_csv(OUT_DIR / "simplification_thresholds_long.csv", index=False)

    summary = (
        results
        .groupby("method")
        .agg(
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
            weighted_mcc_mean=("weighted_mcc", "mean"),
            weighted_mcc_std=("weighted_mcc", "std"),
            unweighted_f1_mean=("unweighted_f1", "mean"),
            unweighted_mcc_mean=("unweighted_mcc", "mean"),
            weighted_precision_mean=("weighted_precision", "mean"),
            weighted_recall_mean=("weighted_recall", "mean"),
        )
        .reset_index()
        .sort_values(["weighted_f1_mean", "weighted_mcc_mean"], ascending=False)
    )

    summary.to_csv(OUT_DIR / "simplification_lockbox_summary.csv", index=False)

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

    threshold_summary.to_csv(OUT_DIR / "simplification_threshold_summary.csv", index=False)

    print("\n=== V9 SIMPLIFICATION LOCKBOX SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== V9 SIMPLIFICATION THRESHOLD SUMMARY ===")
    print(threshold_summary.to_string(index=False))

    print("\nKaydedildi:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()