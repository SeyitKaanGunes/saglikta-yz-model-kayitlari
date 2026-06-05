import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from train_baseline_catboost import load_train_files, prepare_X_y


MODEL_PATH = Path("run6_final/models/catboost_v6_targetweighted_soft_depth5_drop90.cbm")
METADATA_PATH = Path("run6_final/models/metadata.json")
OUT_DIR = Path("run13_shap_v6_by_panel")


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

    model = CatBoostClassifier()
    model.load_model(MODEL_PATH)

    all_panel_family_rows = []
    all_panel_top_rows = []

    rng = np.random.default_rng(42)

    for panel, panel_df in df.groupby("Panel"):
        print(f"\nPanel işleniyor: {panel}")

        idx = panel_df.index.to_numpy()
        n = min(300, len(idx))
        sample_idx = rng.choice(idx, size=n, replace=False)

        X_sample = X.loc[sample_idx].copy()

        pool = Pool(X_sample, cat_features=cat_idx)

        print(f"SHAP hesaplanıyor... örnek sayısı: {len(X_sample)}")
        shap_values = model.get_feature_importance(pool, type="ShapValues")

        shap_matrix = shap_values[:, :-1]
        abs_shap = np.abs(shap_matrix)

        shap_df = pd.DataFrame({
            "panel": panel,
            "feature": X_sample.columns,
            "mean_abs_shap": abs_shap.mean(axis=0),
        })

        shap_df["family"] = shap_df["feature"].apply(get_family)

        total = shap_df["mean_abs_shap"].sum()
        shap_df["mean_abs_shap_pct"] = shap_df["mean_abs_shap"] / total * 100

        family_summary = (
            shap_df.groupby(["panel", "family"])
            .agg(
                feature_count=("feature", "count"),
                total_mean_abs_shap=("mean_abs_shap", "sum"),
                total_mean_abs_shap_pct=("mean_abs_shap_pct", "sum"),
                mean_abs_shap=("mean_abs_shap", "mean"),
            )
            .reset_index()
            .sort_values(["panel", "total_mean_abs_shap_pct"], ascending=[True, False])
        )

        top_features = shap_df.sort_values("mean_abs_shap", ascending=False).head(30)

        family_summary.to_csv(OUT_DIR / f"{panel}_shap_family_summary.csv", index=False)
        top_features.to_csv(OUT_DIR / f"{panel}_shap_top30_features.csv", index=False)

        all_panel_family_rows.append(family_summary)
        all_panel_top_rows.append(top_features)

        print(f"\n=== {panel} SHAP FAMILY SUMMARY ===")
        print(family_summary.to_string(index=False))

        print(f"\n=== {panel} SHAP TOP 15 FEATURES ===")
        print(top_features.head(15).to_string(index=False))

    combined_family = pd.concat(all_panel_family_rows, ignore_index=True)
    combined_top = pd.concat(all_panel_top_rows, ignore_index=True)

    combined_family.to_csv(OUT_DIR / "combined_panel_family_summary.csv", index=False)
    combined_top.to_csv(OUT_DIR / "combined_panel_top_features.csv", index=False)

    pivot = combined_family.pivot_table(
        index="family",
        columns="panel",
        values="total_mean_abs_shap_pct",
        fill_value=0,
    ).reset_index()

    pivot.to_csv(OUT_DIR / "panel_family_shap_pivot.csv", index=False)

    print("\n=== PANEL FAMILY SHAP PIVOT ===")
    print(pivot.to_string(index=False))

    print("\nKaydedilen klasör:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()