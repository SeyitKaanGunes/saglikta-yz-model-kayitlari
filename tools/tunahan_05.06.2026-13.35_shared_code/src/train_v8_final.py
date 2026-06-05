import argparse
import json
from pathlib import Path
import joblib

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from train_baseline_catboost import load_train_files, prepare_X_y


def make_preprocessor(X, cat_cols):
    cat_cols = [c for c in cat_cols if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )

    return preprocessor, num_cols, cat_cols


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run8_final")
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
    X, y, cat_cols, _ = prepare_X_y(df)

    missing_rate = X.isna().mean()
    drop_cols = missing_rate[missing_rate >= args.drop_missing_threshold].index.tolist()

    print(f"Başlangıç feature sayısı: {X.shape[1]}")
    print(f"Silinecek feature sayısı: {len(drop_cols)}")
    print("Silinen feature'lar:", drop_cols)

    if drop_cols:
        X = X.drop(columns=drop_cols)
        cat_cols = [c for c in cat_cols if c in X.columns]

    print(f"Final feature sayısı: {X.shape[1]}")
    print(f"Kategorik feature sayısı: {len(cat_cols)}")

    preprocessor, num_cols, final_cat_cols = make_preprocessor(X, cat_cols)

    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        min_samples_split=4,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=args.seed,
        n_jobs=-1,
        bootstrap=True,
    )

    pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", clf),
        ]
    )

    print("Final v8 RandomForest modeli eğitiliyor...")
    pipe.fit(X, y)

    model_path = model_dir / "random_forest_v8_balanced_drop90.joblib"
    joblib.dump(pipe, model_path)

    metadata = {
        "model_name": "random_forest_v8_balanced_drop90",
        "model_path": str(model_path),
        "feature_cols": list(X.columns),
        "cat_cols": final_cat_cols,
        "num_cols": num_cols,
        "dropped_features": drop_cols,
        "drop_missing_threshold": args.drop_missing_threshold,
        "label_mapping_assumption": {
            "1": "Patojenik",
            "0": "Benign"
        },
        "note": "Bu model v9 blend içinde probability sağlayıcısı olarak kullanılacak. Tek başına ana aday değildir.",
        "sklearn_params": {
            "n_estimators": 500,
            "max_depth": None,
            "min_samples_leaf": 2,
            "min_samples_split": 4,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
            "bootstrap": True
        }
    }

    with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n=== Bitti ===")
    print(f"Model kaydedildi: {model_path}")
    print(f"Metadata kaydedildi: {model_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()