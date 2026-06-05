import argparse
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-file", default="./run1/outputs/missingness_report.csv")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    files = sorted(data_dir.glob("YARISMA_TRAIN_*.csv"))

    if not files:
        raise FileNotFoundError(f"TRAIN CSV bulunamadı: {data_dir}")

    frames = []
    for file in files:
        panel = file.stem.replace("YARISMA_TRAIN_", "")
        df = pd.read_csv(file)
        df["Panel"] = panel
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)

    drop_cols = [c for c in ["Variant_ID", "Label", "Panel"] if c in df_all.columns]
    features = df_all.drop(columns=drop_cols)

    rows = []
    for col in features.columns:
        rows.append({
            "feature": col,
            "family": col.split("_")[0] if "_" in col else col,
            "dtype": str(features[col].dtype),
            "missing_rate": float(features[col].isna().mean()),
            "missing_count": int(features[col].isna().sum()),
            "nunique_without_missing": int(features[col].nunique(dropna=True)),
            "nunique_with_missing": int(features[col].nunique(dropna=False)),
        })

    report = pd.DataFrame(rows).sort_values(
        ["missing_rate", "feature"],
        ascending=[False, True]
    )

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out_file, index=False)

    print("\nEn çok eksik değer içeren 40 kolon:")
    print(report.head(40).to_string(index=False))

    print("\nÖzet:")
    print("Toplam feature sayısı:", len(report))
    print("Tamamen boş kolon sayısı:", int((report["missing_rate"] == 1.0).sum()))
    print("%95+ eksik kolon sayısı:", int((report["missing_rate"] >= 0.95).sum()))
    print("%90+ eksik kolon sayısı:", int((report["missing_rate"] >= 0.90).sum()))
    print("%80+ eksik kolon sayısı:", int((report["missing_rate"] >= 0.80).sum()))

    print(f"\nRapor kaydedildi: {out_file}")


if __name__ == "__main__":
    main()