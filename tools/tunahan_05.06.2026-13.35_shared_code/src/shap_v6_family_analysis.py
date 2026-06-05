import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from train_baseline_catboost import load_train_files, prepare_X_y


MODEL_PATH = Path("run6_final/models/catboost_v6_targetweighted_soft_depth5_drop90.cbm")
METADATA_PATH = Path("run6_final/models/metadata.json")
OUT_DIR = Path("run12_shap_v6")


def get_family(feature: str):
    f = feature.lower()

    if "missing" in f:
        return "missingness"
    if feature.startswith("AL_"):
        return "AL_frequency_population"
    if feature.startswith("EK_") or feature.startswith("EK_num_"):
        return "EK_conservation"
    if feature.startswith("AA_") or feature == "AA_pair":
        return "AA_amino_acid"
    if feature.startswith("CAT_"):
        return "CAT_metadata"
    if feature == "Panel":
        return "panel"
    return "other"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print("Veriler okunuyor...")
    df = load_train_files(Path("../data"))

    print("Feature engineering uygulanıyor...")
    X, y, cat_cols, _ = prepare_X_y(df)

    feature_cols = metadata["feature_cols"]
    cat_cols = [c for c in metadata["cat_cols"] if c in feature_cols]

    for col in feature_cols:
        if col not in X.columns:
            X[col] = np.nan

    X = X[feature_cols].copy()
    cat_idx = [X.columns.get_loc(c) for c in cat_cols]

    # SHAP pahalı olabilir; dengeli örneklem alıyoruz.
    sample_parts = []
    for panel, p in df.groupby("Panel"):
        idx = p.index.to_numpy()
        n = min(250, len(idx))
        rng = np.random.default_rng(42)
        chosen = rng.choice(idx, size=n, replace=False)
        sample_parts.append(chosen)

    sample_idx = np.concatenate(sample_parts)
    X_sample = X.loc[sample_idx].copy()
    df_sample = df.loc[sample_idx, ["Variant_ID", "Panel", "Label"]].copy()

    print("Örneklem boyutu:", len(X_sample))

    model = CatBoostClassifier()
    model.load_model(MODEL_PATH)

    pool = Pool(X_sample, cat_features=cat_idx)

    print("SHAP hesaplanıyor...")
    shap_values = model.get_feature_importance(pool, type="ShapValues")

    # Son kolon expected value; onu çıkarıyoruz.
    shap_matrix = shap_values[:, :-1]

    abs_shap = np.abs(shap_matrix)

    shap_df = pd.DataFrame({
        "feature": X_sample.columns,
        "mean_abs_shap": abs_shap.mean(axis=0),
    })

    shap_df["family"] = shap_df["feature"].apply(get_family)
    shap_df = shap_df.sort_values("mean_abs_shap", ascending=False)

    total = shap_df["mean_abs_shap"].sum()
    shap_df["mean_abs_shap_pct"] = shap_df["mean_abs_shap"] / total * 100

    family_summary = (
        shap_df.groupby("family")
        .agg(
            feature_count=("feature", "count"),
            total_mean_abs_shap=("mean_abs_shap", "sum"),
            total_mean_abs_shap_pct=("mean_abs_shap_pct", "sum"),
            mean_abs_shap=("mean_abs_shap", "mean"),
        )
        .reset_index()
        .sort_values("total_mean_abs_shap_pct", ascending=False)
    )

    shap_df.to_csv(OUT_DIR / "v6_shap_feature_importance.csv", index=False)
    family_summary.to_csv(OUT_DIR / "v6_shap_family_summary.csv", index=False)

    print("\n=== V6 SHAP FAMILY SUMMARY ===")
    print(family_summary.to_string(index=False))

    print("\n=== V6 SHAP TOP 30 FEATURES ===")
    print(shap_df.head(30).to_string(index=False))

    print("\nKaydedildi:")
    print(OUT_DIR / "v6_shap_feature_importance.csv")
    print(OUT_DIR / "v6_shap_family_summary.csv")


if __name__ == "__main__":
    main()