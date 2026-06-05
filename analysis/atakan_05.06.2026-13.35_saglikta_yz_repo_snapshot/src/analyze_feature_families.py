from pathlib import Path
import pandas as pd


FILES = {
    "v2_catboost": Path("run2_final/outputs/feature_importance_v2.csv"),
    "v3_catboost": Path("run3_final/outputs/feature_importance_v3.csv"),
    "v6_catboost": Path("run6_final/outputs/feature_importance_v6.csv"),
}


def get_family(feature: str):
    if feature.startswith("AL_"):
        return "AL_frequency_population"
    if feature.startswith("AA_") or feature == "AA_pair":
        return "AA_amino_acid"
    if feature.startswith("EK_") or feature.startswith("EK_num_"):
        return "EK_conservation"
    if feature.startswith("CAT_"):
        return "CAT_metadata"
    if "missing" in feature.lower():
        return "missingness"
    if feature == "Panel":
        return "panel"
    return "other"


def main():
    out_dir = Path("run_feature_family_analysis")
    out_dir.mkdir(exist_ok=True)

    all_rows = []

    for model_name, path in FILES.items():
        if not path.exists():
            print(f"[UYARI] Dosya bulunamadı: {path}")
            continue

        df = pd.read_csv(path)

        if "feature" not in df.columns or "importance" not in df.columns:
            raise ValueError(f"{path} içinde feature / importance kolonları yok.")

        df["model"] = model_name
        df["family"] = df["feature"].apply(get_family)

        total_importance = df["importance"].sum()
        if total_importance > 0:
            df["importance_pct"] = df["importance"] / total_importance * 100
        else:
            df["importance_pct"] = 0

        all_rows.append(df)

        family_summary = (
            df.groupby("family")
            .agg(
                feature_count=("feature", "count"),
                total_importance=("importance", "sum"),
                total_importance_pct=("importance_pct", "sum"),
                mean_importance=("importance", "mean"),
            )
            .reset_index()
            .sort_values("total_importance_pct", ascending=False)
        )

        top_features = df.sort_values("importance", ascending=False).head(40)

        family_summary.to_csv(out_dir / f"{model_name}_family_summary.csv", index=False)
        top_features.to_csv(out_dir / f"{model_name}_top40_features.csv", index=False)

        print(f"\n=== {model_name} FAMILY SUMMARY ===")
        print(family_summary.to_string(index=False))

        print(f"\n=== {model_name} TOP 20 FEATURES ===")
        print(top_features[["feature", "family", "importance", "importance_pct"]].head(20).to_string(index=False))

    if all_rows:
        all_df = pd.concat(all_rows, ignore_index=True)
        all_df.to_csv(out_dir / "all_feature_importances_long.csv", index=False)

        combined_family = (
            all_df.groupby(["model", "family"])
            .agg(
                feature_count=("feature", "count"),
                total_importance=("importance", "sum"),
                total_importance_pct=("importance_pct", "sum"),
            )
            .reset_index()
            .sort_values(["model", "total_importance_pct"], ascending=[True, False])
        )
        combined_family.to_csv(out_dir / "combined_family_summary.csv", index=False)

        pivot = combined_family.pivot_table(
            index="family",
            columns="model",
            values="total_importance_pct",
            fill_value=0,
        ).reset_index()

        pivot.to_csv(out_dir / "family_importance_pivot.csv", index=False)

        print("\n=== FAMILY IMPORTANCE PIVOT ===")
        print(pivot.to_string(index=False))

    print("\nKaydedilen klasör:")
    print(out_dir)


if __name__ == "__main__":
    main()