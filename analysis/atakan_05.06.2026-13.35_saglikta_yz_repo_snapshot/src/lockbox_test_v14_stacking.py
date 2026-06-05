import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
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
V9_OOF = Path("run9_blend_v2_v3_v6_v8/blend_oof_predictions.csv")

OUT_DIR = Path("run22_v14_stacking_lockbox")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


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

    v9 = pd.read_csv(V9_OOF)[key_cols + ["blend_probability", "blend_label", "threshold"]].rename(
        columns={
            "blend_probability": "prob_v9",
            "blend_label": "label_v9",
            "threshold": "threshold_v9",
        }
    )

    df = v2.merge(v3, on=key_cols, how="inner")
    df = df.merge(v6, on=key_cols, how="inner")
    df = df.merge(v8, on=key_cols, how="inner")
    df = df.merge(v9, on=key_cols, how="inner")

    if len(df) != len(v2):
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


def tune_panel_thresholds(df, prob_col):
    thresholds = {}

    for panel in PANEL_ORDER:
        p = df[df["Panel"] == panel].copy()

        y = p["Label"].astype(int).values
        prob = p[prob_col].values
        weights = build_target_weights(p)

        t, _ = best_threshold(y, prob, sample_weight=weights)
        thresholds[panel] = t

    return thresholds


def apply_panel_thresholds(df, prob_col, thresholds):
    pred = np.zeros(len(df), dtype=int)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        pred[idx] = (df.loc[idx, prob_col].values >= thresholds[panel]).astype(int)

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


def evaluate(df, prob_col, pred):
    y = df["Label"].astype(int).values
    prob = df[prob_col].values
    weights = build_target_weights(df)

    return {
        "unweighted": metric_dict(y, prob, pred),
        "weighted": metric_dict(y, prob, pred, sample_weight=weights),
    }


def make_global_features(df):
    X = pd.DataFrame({
        "logit_v2": logit(df["prob_v2"].values),
        "logit_v3": logit(df["prob_v3"].values),
        "logit_v6": logit(df["prob_v6"].values),
        "logit_v8": logit(df["prob_v8"].values),
    })

    panel_dummies = pd.get_dummies(df["Panel"].astype(str), prefix="panel")

    for col in ["panel_MASTER", "panel_KANSER", "panel_PAH", "panel_CFTR"]:
        if col not in panel_dummies.columns:
            panel_dummies[col] = 0

    panel_dummies = panel_dummies[["panel_MASTER", "panel_KANSER", "panel_PAH", "panel_CFTR"]]

    X = pd.concat([X.reset_index(drop=True), panel_dummies.reset_index(drop=True)], axis=1)
    return X


def make_prob_features(df):
    return pd.DataFrame({
        "logit_v2": logit(df["prob_v2"].values),
        "logit_v3": logit(df["prob_v3"].values),
        "logit_v6": logit(df["prob_v6"].values),
        "logit_v8": logit(df["prob_v8"].values),
    })


def fit_global_stack(tune_df):
    X = make_global_features(tune_df)
    y = tune_df["Label"].astype(int).values
    w = build_target_weights(tune_df)

    model = LogisticRegression(
        C=0.3,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
    )
    model.fit(X, y, sample_weight=w)
    return model


def predict_global_stack(model, df):
    X = make_global_features(df)
    return model.predict_proba(X)[:, 1]


def fit_panel_stacks(tune_df):
    models = {}

    for panel in PANEL_ORDER:
        p = tune_df[tune_df["Panel"] == panel].copy()

        X = make_prob_features(p)
        y = p["Label"].astype(int).values
        w = build_target_weights(p)

        model = LogisticRegression(
            C=0.3,
            penalty="l2",
            solver="lbfgs",
            max_iter=1000,
        )
        model.fit(X, y, sample_weight=w)
        models[panel] = model

    return models


def predict_panel_stacks(models, df):
    prob = np.zeros(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        p = df.loc[idx].copy()

        X = make_prob_features(p)
        prob[idx] = models[panel].predict_proba(X)[:, 1]

    return prob


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    groups = df["Variant_ID"].astype(str).values
    strat_y = df["Panel"].astype(str) + "_" + df["Label"].astype(str)

    seeds = [42, 2026, 777, 123, 999]
    n_splits = 3

    rows = []
    coef_rows = []
    threshold_rows = []

    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

        for fold, (tune_idx, lock_idx) in enumerate(cv.split(df, strat_y, groups), start=1):
            tune_df = df.iloc[tune_idx].copy()
            lock_df = df.iloc[lock_idx].copy()

            # current v9 fixed
            current_pred = lock_df["label_v9"].astype(int).values
            current_result = evaluate(lock_df, "prob_v9", current_pred)

            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "current_v9_fixed",
                "weighted_f1": current_result["weighted"]["f1"],
                "weighted_mcc": current_result["weighted"]["mcc"],
                "unweighted_f1": current_result["unweighted"]["f1"],
                "unweighted_mcc": current_result["unweighted"]["mcc"],
                "weighted_precision": current_result["weighted"]["precision"],
                "weighted_recall": current_result["weighted"]["recall"],
            })

            # global stack
            global_model = fit_global_stack(tune_df)

            tune_df["prob_global_stack"] = predict_global_stack(global_model, tune_df)
            lock_df["prob_global_stack"] = predict_global_stack(global_model, lock_df)

            global_thresholds = tune_panel_thresholds(tune_df, "prob_global_stack")
            global_pred = apply_panel_thresholds(lock_df, "prob_global_stack", global_thresholds)
            global_result = evaluate(lock_df, "prob_global_stack", global_pred)

            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "global_logistic_stack",
                "weighted_f1": global_result["weighted"]["f1"],
                "weighted_mcc": global_result["weighted"]["mcc"],
                "unweighted_f1": global_result["unweighted"]["f1"],
                "unweighted_mcc": global_result["unweighted"]["mcc"],
                "weighted_precision": global_result["weighted"]["precision"],
                "weighted_recall": global_result["weighted"]["recall"],
            })

            for panel, t in global_thresholds.items():
                threshold_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "method": "global_logistic_stack",
                    "panel": panel,
                    "threshold": t,
                })

            coef_names = list(make_global_features(tune_df).columns)
            for name, coef in zip(coef_names, global_model.coef_[0]):
                coef_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "method": "global_logistic_stack",
                    "panel": "GLOBAL",
                    "feature": name,
                    "coef": coef,
                })

            # panel stack
            panel_models = fit_panel_stacks(tune_df)

            tune_df["prob_panel_stack"] = predict_panel_stacks(panel_models, tune_df)
            lock_df["prob_panel_stack"] = predict_panel_stacks(panel_models, lock_df)

            panel_thresholds = tune_panel_thresholds(tune_df, "prob_panel_stack")
            panel_pred = apply_panel_thresholds(lock_df, "prob_panel_stack", panel_thresholds)
            panel_result = evaluate(lock_df, "prob_panel_stack", panel_pred)

            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "panel_logistic_stack",
                "weighted_f1": panel_result["weighted"]["f1"],
                "weighted_mcc": panel_result["weighted"]["mcc"],
                "unweighted_f1": panel_result["unweighted"]["f1"],
                "unweighted_mcc": panel_result["unweighted"]["mcc"],
                "weighted_precision": panel_result["weighted"]["precision"],
                "weighted_recall": panel_result["weighted"]["recall"],
            })

            for panel, t in panel_thresholds.items():
                threshold_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "method": "panel_logistic_stack",
                    "panel": panel,
                    "threshold": t,
                })

            for panel, model in panel_models.items():
                for name, coef in zip(["logit_v2", "logit_v3", "logit_v6", "logit_v8"], model.coef_[0]):
                    coef_rows.append({
                        "seed": seed,
                        "fold": fold,
                        "method": "panel_logistic_stack",
                        "panel": panel,
                        "feature": name,
                        "coef": coef,
                    })

    results = pd.DataFrame(rows)
    coefs = pd.DataFrame(coef_rows)
    thresholds = pd.DataFrame(threshold_rows)

    results.to_csv(OUT_DIR / "v14_lockbox_results_long.csv", index=False)
    coefs.to_csv(OUT_DIR / "v14_stack_coefficients_long.csv", index=False)
    thresholds.to_csv(OUT_DIR / "v14_thresholds_long.csv", index=False)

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

    summary.to_csv(OUT_DIR / "v14_lockbox_summary.csv", index=False)

    coef_summary = (
        coefs
        .groupby(["method", "panel", "feature"])
        .agg(
            coef_mean=("coef", "mean"),
            coef_std=("coef", "std"),
            coef_min=("coef", "min"),
            coef_max=("coef", "max"),
        )
        .reset_index()
    )
    coef_summary.to_csv(OUT_DIR / "v14_coefficient_summary.csv", index=False)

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
    threshold_summary.to_csv(OUT_DIR / "v14_threshold_summary.csv", index=False)

    print("\n=== V14 STACKING LOCKBOX SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== V14 STACKING COEFFICIENT SUMMARY ===")
    print(coef_summary.to_string(index=False))

    print("\n=== V14 STACKING THRESHOLD SUMMARY ===")
    print(threshold_summary.to_string(index=False))

    print("\nKaydedildi:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()