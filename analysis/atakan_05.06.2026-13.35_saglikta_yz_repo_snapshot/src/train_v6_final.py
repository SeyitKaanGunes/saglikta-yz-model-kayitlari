import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from train_baseline_catboost import (
    PANEL_ORDER,
    TARGET_TEST_COUNTS,
    load_train_files,
    prepare_X_y,
    weights_for_target_prevalence,
)


V6_PANEL_THRESHOLDS = {
    "MASTER": 0.610,
    "KANSER": 0.725,
    "PAH": 0.555,
    "CFTR": 0.545,
}


def build_target_weights(df, y, strength=0.5):
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_panel = y[idx]

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)

        w = weights_for_target_prevalence(y_panel, target_prev)
        w = np.power(w, strength)

        weights[idx] = w

    return weights


def read_cv_best_iterations(metrics_path):
    path = Path(metrics_path)
    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    fold_metrics = metrics.get("fold_metrics", [])
    best_iters = [
        int(row["best_iteration"])
        for row in fold_metrics
        if row.get("best_iteration") is not None
    ]

    if not best_iters:
        return None

    chosen = max(80, int(round(median(best_iters))))
    return chosen, best_iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run6_final")
    parser.add_argument(
        "--cv-metrics",
        default="./run6_target_weighted/v6_04_target_weight_soft_depth5/metrics.json",
    )
    parser.add_argument("--drop-missing-threshold", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    model_dir = out_dir / "models"
    output_dir = out_dir / "outputs"
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Veriler okunuyor...")
    df = load_train_files(Path(args.data_dir))

    print("Feature engineering uygulanıyor...")
    X, y, cat_cols, cat_idx = prepare_X_y(df)

    missing_rate = X.isna().mean()
    drop_cols = missing_rate[missing_rate >= args.drop_missing_threshold].index.tolist()

    print(f"Başlangıç feature sayısı: {X.shape[1]}")
    print(f"Silinecek feature sayısı: {len(drop_cols)}")
    print("Silinen feature'lar:", drop_cols)

    if drop_cols:
        X = X.drop(columns=drop_cols)
        cat_cols = [c for c in cat_cols if c in X.columns]
        cat_idx = [X.columns.get_loc(c) for c in cat_cols]

    print(f"Final feature sayısı: {X.shape[1]}")

    cv_info = read_cv_best_iterations(args.cv_metrics)
    if args.iterations is not None:
        final_iterations = args.iterations
        best_iterations_from_cv = None
    elif cv_info is not None:
        final_iterations, best_iterations_from_cv = cv_info
    else:
        final_iterations = 500
        best_iterations_from_cv = None

    print(f"Final iterations: {final_iterations}")
    if best_iterations_from_cv is not None:
        print("CV fold best_iterations:", best_iterations_from_cv)

    train_weights = build_target_weights(df, y, strength=0.5)

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="F1",
        custom_metric=["F1", "MCC", "AUC", "PRAUC", "Precision", "Recall"],
        iterations=final_iterations,
        learning_rate=0.035,
        depth=5,
        l2_leaf_reg=14.0,
        random_seed=args.seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )

    print("Final v6_04 model eğitiliyor...")
    pool = Pool(X, y, cat_features=cat_idx, weight=train_weights)
    model.fit(pool)

    model_path = model_dir / "catboost_v6_targetweighted_soft_depth5_drop90.cbm"
    model.save_model(model_path)

    fi = pd.DataFrame({
        "feature": X.columns,
        "importance": model.get_feature_importance(pool),
    }).sort_values("importance", ascending=False)
    fi.to_csv(output_dir / "feature_importance_v6.csv", index=False)

    metadata = {
        "model_name": "catboost_v6_targetweighted_soft_depth5_drop90",
        "model_path": str(model_path),
        "feature_cols": list(X.columns),
        "cat_cols": cat_cols,
        "dropped_features": drop_cols,
        "drop_missing_threshold": args.drop_missing_threshold,
        "final_iterations": final_iterations,
        "cv_best_iterations": best_iterations_from_cv,
        "label_mapping_assumption": {
            "1": "Patojenik",
            "0": "Benign"
        },
        "thresholds": {
            "panel_target_prevalence": V6_PANEL_THRESHOLDS,
            "global_train_f1_best_from_cv": 0.255,
            "global_target_weighted_best_from_cv": 0.620
        },
        "catboost_params": {
            "iterations": final_iterations,
            "learning_rate": 0.035,
            "depth": 5,
            "l2_leaf_reg": 14.0,
            "sample_weight": "target_prevalence_weight_strength_0.5",
            "auto_class_weights": None
        }
    }

    with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n=== Bitti ===")
    print(f"Model kaydedildi: {model_path}")
    print(f"Metadata kaydedildi: {model_dir / 'metadata.json'}")
    print(f"Feature importance: {output_dir / 'feature_importance_v6.csv'}")


if __name__ == "__main__":
    main()