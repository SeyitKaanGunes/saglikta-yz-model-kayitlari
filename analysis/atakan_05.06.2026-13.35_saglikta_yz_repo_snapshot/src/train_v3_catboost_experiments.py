import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from train_baseline_catboost import (
    PANEL_ORDER,
    TARGET_TEST_COUNTS,
    load_train_files,
    prepare_X_y,
    weights_for_target_prevalence,
)


def metric_dict(y_true, probs, threshold=0.5, sample_weight=None):
    pred = (probs >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "recall": float(recall_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred, sample_weight=sample_weight)),
        "roc_auc": float(roc_auc_score(y_true, probs, sample_weight=sample_weight)),
        "pr_auc": float(average_precision_score(y_true, probs, sample_weight=sample_weight)),
    }


def best_threshold(y_true, probs, sample_weight=None):
    best_t = 0.5
    best_f1 = -1.0

    for t in np.linspace(0.05, 0.95, 181):
        pred = (probs >= t).astype(int)
        f1 = f1_score(y_true, pred, sample_weight=sample_weight, zero_division=0)

        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)

    return best_t, best_f1


def build_target_weights(df, y):
    weights = np.ones(len(df), dtype=float)
    panels = df["Panel"].astype(str).values

    for panel in PANEL_ORDER:
        idx = panels == panel
        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)
        weights[idx] = weights_for_target_prevalence(y[idx], target_prev)

    return weights


def get_drop90_features(X):
    missing_rate = X.isna().mean()
    return missing_rate[missing_rate >= 0.90].index.tolist()


def run_experiment(df, X, y, cat_cols, drop_cols, config, out_dir, n_splits=3, seed=42):
    name = config["name"]

    X_exp = X.copy()

    if drop_cols:
        X_exp = X_exp.drop(columns=drop_cols)

    cat_cols_exp = [c for c in cat_cols if c in X_exp.columns]
    cat_idx_exp = [X_exp.columns.get_loc(c) for c in cat_cols_exp]

    groups = df["Variant_ID"].astype(str).values

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    oof = np.zeros(len(df), dtype=float)
    fold_rows = []

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_exp, y, groups), start=1):
        params = {
            "loss_function": "Logloss",
            "eval_metric": "F1",
            "custom_metric": ["F1", "MCC", "AUC", "PRAUC", "Precision", "Recall"],
            "iterations": config["iterations"],
            "learning_rate": config["learning_rate"],
            "depth": config["depth"],
            "l2_leaf_reg": config["l2_leaf_reg"],
            "random_seed": seed + fold,
            "od_type": "Iter",
            "od_wait": config["od_wait"],
            "verbose": False,
            "allow_writing_files": False,
            "thread_count": -1,
        }

        if config["auto_class_weights"] is not None:
            params["auto_class_weights"] = config["auto_class_weights"]

        model = CatBoostClassifier(**params)

        train_pool = Pool(X_exp.iloc[tr_idx], y[tr_idx], cat_features=cat_idx_exp)
        valid_pool = Pool(X_exp.iloc[va_idx], y[va_idx], cat_features=cat_idx_exp)

        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

        probs = model.predict_proba(valid_pool)[:, 1]
        oof[va_idx] = probs

        fold_metrics = metric_dict(y[va_idx], probs, threshold=0.5)
        fold_metrics["fold"] = fold
        fold_metrics["best_iteration"] = int(model.get_best_iteration() or config["iterations"])
        fold_rows.append(fold_metrics)

        print(
            f"{name} | fold {fold} | "
            f"F1@0.5={fold_metrics['f1']:.4f} | "
            f"MCC@0.5={fold_metrics['mcc']:.4f}"
        )

    target_weights = build_target_weights(df, y)

    train_best_t, train_best_f1 = best_threshold(y, oof)
    weighted_best_t, weighted_best_f1 = best_threshold(y, oof, sample_weight=target_weights)

    panel_thresholds = {}

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)

        w_panel = weights_for_target_prevalence(y[idx], target_prev)
        t_panel, f1_panel = best_threshold(y[idx], oof[idx], sample_weight=w_panel)

        panel_thresholds[panel] = {
            "threshold": t_panel,
            "target_weighted_f1": f1_panel,
            "metrics_unweighted_at_panel_threshold": metric_dict(
                y[idx],
                oof[idx],
                threshold=t_panel,
            ),
        }

    result = {
        "experiment": name,
        "config": config,
        "feature_count": int(X_exp.shape[1]),
        "dropped_feature_count": int(len(drop_cols)),
        "dropped_features": drop_cols,
        "overall_at_0_5": metric_dict(y, oof, threshold=0.5),
        "train_best_threshold": {
            "threshold": train_best_t,
            "f1": train_best_f1,
            "metrics": metric_dict(y, oof, threshold=train_best_t),
        },
        "target_weighted_best_threshold": {
            "threshold": weighted_best_t,
            "f1": weighted_best_f1,
            "metrics": metric_dict(
                y,
                oof,
                threshold=weighted_best_t,
                sample_weight=target_weights,
            ),
        },
        "panel_thresholds": panel_thresholds,
        "fold_metrics": fold_rows,
    }

    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    oof_df = df[["Variant_ID", "Panel", "Label"]].copy()
    oof_df["pathogenic_probability"] = oof
    oof_df.to_csv(exp_dir / "oof_predictions.csv", index=False)

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    summary_row = {
        "experiment": name,
        "feature_count": result["feature_count"],
        "dropped_feature_count": result["dropped_feature_count"],
        "f1_at_0_5": result["overall_at_0_5"]["f1"],
        "precision_at_0_5": result["overall_at_0_5"]["precision"],
        "recall_at_0_5": result["overall_at_0_5"]["recall"],
        "mcc_at_0_5": result["overall_at_0_5"]["mcc"],
        "roc_auc": result["overall_at_0_5"]["roc_auc"],
        "pr_auc": result["overall_at_0_5"]["pr_auc"],
        "train_best_threshold": result["train_best_threshold"]["threshold"],
        "train_best_f1": result["train_best_threshold"]["f1"],
        "target_weighted_best_threshold": result["target_weighted_best_threshold"]["threshold"],
        "target_weighted_best_f1": result["target_weighted_best_threshold"]["f1"],
        "target_weighted_best_mcc": result["target_weighted_best_threshold"]["metrics"]["mcc"],
    }

    return summary_row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run3_catboost_experiments")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Veriler okunuyor...")
    df = load_train_files(Path(args.data_dir))

    print("Feature engineering uygulanıyor...")
    X, y, cat_cols, cat_idx = prepare_X_y(df)

    drop90_cols = get_drop90_features(X)

    print("Başlangıç feature sayısı:", X.shape[1])
    print("Drop90 silinecek feature sayısı:", len(drop90_cols))
    print("Drop90 silinecek feature'lar:", drop90_cols)

    experiments = [
        {
            "name": "v3_01_v2_base_drop90",
            "iterations": 350,
            "learning_rate": 0.05,
            "depth": 4,
            "l2_leaf_reg": 8.0,
            "od_wait": 40,
            "auto_class_weights": "Balanced",
        },
        {
            "name": "v3_02_longer_lower_lr",
            "iterations": 650,
            "learning_rate": 0.03,
            "depth": 4,
            "l2_leaf_reg": 8.0,
            "od_wait": 70,
            "auto_class_weights": "Balanced",
        },
        {
            "name": "v3_03_depth5_regularized",
            "iterations": 500,
            "learning_rate": 0.035,
            "depth": 5,
            "l2_leaf_reg": 12.0,
            "od_wait": 60,
            "auto_class_weights": "Balanced",
        },
        {
            "name": "v3_04_depth3_more_regularized",
            "iterations": 700,
            "learning_rate": 0.035,
            "depth": 3,
            "l2_leaf_reg": 14.0,
            "od_wait": 70,
            "auto_class_weights": "Balanced",
        },
        {
            "name": "v3_05_sqrt_balanced",
            "iterations": 500,
            "learning_rate": 0.04,
            "depth": 4,
            "l2_leaf_reg": 10.0,
            "od_wait": 60,
            "auto_class_weights": "SqrtBalanced",
        },
        {
            "name": "v3_06_no_class_weight",
            "iterations": 500,
            "learning_rate": 0.04,
            "depth": 4,
            "l2_leaf_reg": 10.0,
            "od_wait": 60,
            "auto_class_weights": None,
        },
    ]

    summary_rows = []

    for config in experiments:
        print("\n====================================")
        print("Deney:", config["name"])
        print("====================================")

        row = run_experiment(
            df=df,
            X=X,
            y=y,
            cat_cols=cat_cols,
            drop_cols=drop90_cols,
            config=config,
            out_dir=out_dir,
            n_splits=args.n_splits,
            seed=args.seed,
        )

        summary_rows.append(row)

        print("\nDeney özeti:")
        print(json.dumps(row, ensure_ascii=False, indent=2))

    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(
        ["target_weighted_best_f1", "target_weighted_best_mcc", "f1_at_0_5"],
        ascending=False,
    )

    summary.to_csv(out_dir / "summary.csv", index=False)

    print("\n========== GENEL ÖZET ==========")
    print(summary.to_string(index=False))
    print(f"\nKaydedildi: {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()