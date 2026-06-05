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


def best_threshold(y, probs, sample_weight=None):
    best_t = 0.5
    best_f1 = -1.0

    for t in np.linspace(0.05, 0.95, 181):
        pred = (probs >= t).astype(int)
        f1 = f1_score(y, pred, sample_weight=sample_weight, zero_division=0)

        if f1 > best_f1:
            best_t = float(t)
            best_f1 = float(f1)

    return best_t, best_f1


def build_target_weights(df, y, strength=1.0):
    """
    strength=1.0 tam final dağılım ağırlığı.
    strength=0.5 daha yumuşak ağırlık.
    """
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_panel = y[idx]

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)

        w = weights_for_target_prevalence(y_panel, target_prev)

        # strength ile ağırlığı yumuşatıyoruz
        w = np.power(w, strength)
        weights[idx] = w

    return weights


def evaluate_oof(df, y, probs):
    target_weights = build_target_weights(df, y, strength=1.0)

    train_t, train_f1 = best_threshold(y, probs)
    weighted_t, weighted_f1 = best_threshold(y, probs, sample_weight=target_weights)

    panel_thresholds = {}

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_p = y[idx]
        probs_p = probs[idx]

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)
        w_p = weights_for_target_prevalence(y_p, target_prev)

        t_p, f1_p = best_threshold(y_p, probs_p, sample_weight=w_p)

        panel_thresholds[panel] = {
            "threshold": t_p,
            "target_weighted_f1": f1_p,
            "target_weighted_metrics": metric_dict(y_p, probs_p, threshold=t_p, sample_weight=w_p),
            "unweighted_metrics": metric_dict(y_p, probs_p, threshold=t_p),
        }

    result = {
        "overall_at_0_5": metric_dict(y, probs, threshold=0.5),
        "train_best_threshold": {
            "threshold": train_t,
            "f1": train_f1,
            "metrics": metric_dict(y, probs, threshold=train_t),
        },
        "target_weighted_best_threshold": {
            "threshold": weighted_t,
            "f1": weighted_f1,
            "metrics": metric_dict(y, probs, threshold=weighted_t, sample_weight=target_weights),
        },
        "panel_thresholds": panel_thresholds,
    }

    return result


def run_experiment(df, X, y, cat_cols, config, out_dir, n_splits=3, seed=42):
    name = config["name"]

    groups = df["Variant_ID"].astype(str).values

    cat_idx = [X.columns.get_loc(c) for c in cat_cols if c in X.columns]

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    oof = np.zeros(len(df), dtype=float)

    all_train_weights = build_target_weights(
        df,
        y,
        strength=config["weight_strength"],
    )

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y, groups), start=1):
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

        train_pool = Pool(
            X.iloc[tr_idx],
            y[tr_idx],
            cat_features=cat_idx,
            weight=all_train_weights[tr_idx],
        )

        valid_pool = Pool(
            X.iloc[va_idx],
            y[va_idx],
            cat_features=cat_idx,
        )

        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

        probs = model.predict_proba(valid_pool)[:, 1]
        oof[va_idx] = probs

        m = metric_dict(y[va_idx], probs, threshold=0.5)
        print(
            f"{name} | fold {fold} | "
            f"F1@0.5={m['f1']:.4f} | "
            f"MCC@0.5={m['mcc']:.4f}"
        )

    result = evaluate_oof(df, y, oof)

    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    oof_df = df[["Variant_ID", "Panel", "Label"]].copy()
    oof_df["pathogenic_probability"] = oof
    oof_df.to_csv(exp_dir / "oof_predictions.csv", index=False)

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    row = {
        "experiment": name,
        "weight_strength": config["weight_strength"],
        "auto_class_weights": config["auto_class_weights"],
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

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run6_target_weighted")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Veriler okunuyor...")
    df = load_train_files(Path(args.data_dir))

    print("Feature engineering uygulanıyor...")
    X, y, cat_cols, _ = prepare_X_y(df)

    missing_rate = X.isna().mean()
    drop_cols = missing_rate[missing_rate >= 0.90].index.tolist()

    print("Başlangıç feature sayısı:", X.shape[1])
    print("Drop90 silinen feature sayısı:", len(drop_cols))
    print("Drop90 silinen feature'lar:", drop_cols)

    if drop_cols:
        X = X.drop(columns=drop_cols)
        cat_cols = [c for c in cat_cols if c in X.columns]

    print("Final feature sayısı:", X.shape[1])

    experiments = [
        {
            "name": "v6_01_target_weight_full",
            "weight_strength": 1.0,
            "auto_class_weights": None,
            "iterations": 500,
            "learning_rate": 0.04,
            "depth": 4,
            "l2_leaf_reg": 10.0,
            "od_wait": 60,
        },
        {
            "name": "v6_02_target_weight_soft",
            "weight_strength": 0.5,
            "auto_class_weights": None,
            "iterations": 500,
            "learning_rate": 0.04,
            "depth": 4,
            "l2_leaf_reg": 10.0,
            "od_wait": 60,
        },
        {
            "name": "v6_03_target_weight_full_depth5",
            "weight_strength": 1.0,
            "auto_class_weights": None,
            "iterations": 500,
            "learning_rate": 0.035,
            "depth": 5,
            "l2_leaf_reg": 14.0,
            "od_wait": 60,
        },
        {
            "name": "v6_04_target_weight_soft_depth5",
            "weight_strength": 0.5,
            "auto_class_weights": None,
            "iterations": 500,
            "learning_rate": 0.035,
            "depth": 5,
            "l2_leaf_reg": 14.0,
            "od_wait": 60,
        },
        {
            "name": "v6_05_target_weight_very_soft",
            "weight_strength": 0.25,
            "auto_class_weights": None,
            "iterations": 500,
            "learning_rate": 0.04,
            "depth": 4,
            "l2_leaf_reg": 10.0,
            "od_wait": 60,
        },
        {
            "name": "v6_06_target_weight_soft_sqrtbalanced",
            "weight_strength": 0.5,
            "auto_class_weights": "SqrtBalanced",
            "iterations": 500,
            "learning_rate": 0.04,
            "depth": 4,
            "l2_leaf_reg": 10.0,
            "od_wait": 60,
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
            config=config,
            out_dir=out_dir,
            n_splits=args.n_splits,
            seed=args.seed,
        )

        summary_rows.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(
        ["target_weighted_best_f1", "target_weighted_best_mcc"],
        ascending=False,
    )

    summary.to_csv(out_dir / "summary.csv", index=False)

    print("\n========== V6 GENEL ÖZET ==========")
    print(summary.to_string(index=False))
    print(f"\nKaydedildi: {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()