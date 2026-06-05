import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import f1_score, precision_score, recall_score, matthews_corrcoef, roc_auc_score, average_precision_score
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
            best_t = float(t)
            best_f1 = float(f1)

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


def get_high_missing_cols(X, threshold):
    miss = X.isna().mean()
    return miss[miss >= threshold].index.tolist()


def run_experiment(df, name, drop_cols, out_dir, n_splits=3, seed=42):
    X, y, cat_cols, cat_idx = prepare_X_y(df)

    if drop_cols:
        keep_cols = [c for c in X.columns if c not in drop_cols]
        X = X[keep_cols].copy()
        cat_cols = [c for c in cat_cols if c in keep_cols]
        cat_idx = [X.columns.get_loc(c) for c in cat_cols]

    groups = df["Variant_ID"].astype(str).values
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof = np.zeros(len(df), dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y, groups), start=1):
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="F1",
            custom_metric=["F1", "MCC", "AUC", "PRAUC", "Precision", "Recall"],
            iterations=350,
            learning_rate=0.05,
            depth=4,
            l2_leaf_reg=8.0,
            random_seed=seed + fold,
            od_type="Iter",
            od_wait=40,
            verbose=False,
            allow_writing_files=False,
            auto_class_weights="Balanced",
            thread_count=-1,
        )

        train_pool = Pool(X.iloc[tr_idx], y[tr_idx], cat_features=cat_idx)
        valid_pool = Pool(X.iloc[va_idx], y[va_idx], cat_features=cat_idx)

        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        oof[va_idx] = model.predict_proba(valid_pool)[:, 1]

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
            "metrics_unweighted_at_panel_threshold": metric_dict(y[idx], oof[idx], threshold=t_panel),
        }

    result = {
        "experiment": name,
        "feature_count": int(X.shape[1]),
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
            "metrics": metric_dict(y, oof, threshold=weighted_best_t, sample_weight=target_weights),
        },
        "panel_thresholds": panel_thresholds,
    }

    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    oof_df = df[["Variant_ID", "Panel", "Label"]].copy()
    oof_df["pathogenic_probability"] = oof
    oof_df.to_csv(exp_dir / "oof_predictions.csv", index=False)

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run2_missing_experiments")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_train_files(Path(args.data_dir))

    X_base, _, _, _ = prepare_X_y(df)

    drop_95 = get_high_missing_cols(X_base, 0.95)
    drop_90 = get_high_missing_cols(X_base, 0.90)

    experiments = [
        ("v2_a_all_features", []),
        ("v2_b_drop_95_missing", drop_95),
        ("v2_c_drop_90_missing", drop_90),
    ]

    summary_rows = []

    for name, drop_cols in experiments:
        print(f"\n=== Deney başlıyor: {name} ===")
        print("Silinen kolon sayısı:", len(drop_cols))
        if drop_cols:
            print("Silinen kolonlar:", drop_cols)

        result = run_experiment(
            df=df,
            name=name,
            drop_cols=drop_cols,
            out_dir=out_dir,
            n_splits=args.n_splits,
            seed=args.seed,
        )

        row = {
            "experiment": name,
            "feature_count": result["feature_count"],
            "dropped_feature_count": result["dropped_feature_count"],
            "f1_at_0_5": result["overall_at_0_5"]["f1"],
            "mcc_at_0_5": result["overall_at_0_5"]["mcc"],
            "train_best_threshold": result["train_best_threshold"]["threshold"],
            "train_best_f1": result["train_best_threshold"]["f1"],
            "target_weighted_best_threshold": result["target_weighted_best_threshold"]["threshold"],
            "target_weighted_best_f1": result["target_weighted_best_threshold"]["f1"],
            "target_weighted_best_mcc": result["target_weighted_best_threshold"]["metrics"]["mcc"],
        }
        summary_rows.append(row)

        print(json.dumps(row, ensure_ascii=False, indent=2))

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary.csv", index=False)

    print("\n=== ÖZET ===")
    print(summary.to_string(index=False))
    print(f"\nKaydedildi: {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()