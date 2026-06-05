import argparse
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier, Pool

from train_baseline_catboost import load_train_files, prepare_X_y


V2_PANEL_THRESHOLDS = {
    "MASTER": 0.595,
    "KANSER": 0.700,
    "PAH": 0.500,
    "CFTR": 0.525,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run2_final")
    parser.add_argument("--drop-missing-threshold", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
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

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="F1",
        custom_metric=["F1", "MCC", "AUC", "PRAUC", "Precision", "Recall"],
        iterations=220,
        learning_rate=0.05,
        depth=4,
        l2_leaf_reg=8.0,
        random_seed=args.seed,
        verbose=False,
        allow_writing_files=False,
        auto_class_weights="Balanced",
        thread_count=-1,
    )

    print("Final v2 model eğitiliyor...")
    pool = Pool(X, y, cat_features=cat_idx)
    model.fit(pool)

    model_path = model_dir / "catboost_v2_drop90.cbm"
    model.save_model(model_path)

    fi = pd.DataFrame({
        "feature": X.columns,
        "importance": model.get_feature_importance(pool),
    }).sort_values("importance", ascending=False)
    fi.to_csv(output_dir / "feature_importance_v2.csv", index=False)

    metadata = {
        "model_name": "catboost_v2_drop90",
        "model_path": str(model_path),
        "feature_cols": list(X.columns),
        "cat_cols": cat_cols,
        "dropped_features": drop_cols,
        "drop_missing_threshold": args.drop_missing_threshold,
        "label_mapping_assumption": {
            "1": "Patojenik",
            "0": "Benign"
        },
        "thresholds": {
            "panel_target_prevalence": V2_PANEL_THRESHOLDS,
            "global_train_f1_best_from_cv": 0.305,
            "global_target_weighted_best_from_cv": 0.595
        }
    }

    with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n=== Bitti ===")
    print(f"Model kaydedildi: {model_path}")
    print(f"Metadata kaydedildi: {model_dir / 'metadata.json'}")
    print(f"Feature importance: {output_dir / 'feature_importance_v2.csv'}")


if __name__ == "__main__":
    main()