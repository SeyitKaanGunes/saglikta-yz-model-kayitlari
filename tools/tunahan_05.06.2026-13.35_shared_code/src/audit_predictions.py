import argparse
from pathlib import Path
import pandas as pd


EXPECTED_PANELS = {
    "MASTER": 0.735,
    "KANSER": 0.700,
    "PAH": 0.645,
    "CFTR": 0.525,
}

REQUIRED_COLUMNS = [
    "Variant_ID",
    "Panel",
    "pathogenic_probability",
    "threshold",
    "Label",
]


def detect_panel(filename: str):
    upper = filename.upper()
    for panel in EXPECTED_PANELS:
        if panel in upper:
            return panel
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--out-combined", default=None)
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    files = sorted(pred_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"CSV bulunamadı: {pred_dir}")

    seen_panels = {}
    frames = []

    print("\n=== Prediction Audit ===\n")

    for file in files:
        panel = detect_panel(file.name)
        if panel is None:
            print(f"[UYARI] Panel algılanamadı: {file.name}")
            continue

        df = pd.read_csv(file)

        missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"{file.name} eksik kolonlar: {missing_cols}")

        expected_threshold = EXPECTED_PANELS[panel]
        unique_thresholds = sorted(df["threshold"].dropna().unique().tolist())

        if len(unique_thresholds) != 1 or abs(unique_thresholds[0] - expected_threshold) > 1e-9:
            raise ValueError(
                f"{file.name} threshold hatası. "
                f"Beklenen={expected_threshold}, bulunan={unique_thresholds}"
            )

        if not set(df["Label"].dropna().unique()).issubset({0, 1}):
            raise ValueError(f"{file.name} Label sadece 0/1 olmalı.")

        if df["Variant_ID"].isna().any():
            raise ValueError(f"{file.name} Variant_ID içinde boş değer var.")

        if df["pathogenic_probability"].isna().any():
            raise ValueError(f"{file.name} probability içinde NaN var.")

        if ((df["pathogenic_probability"] < 0) | (df["pathogenic_probability"] > 1)).any():
            raise ValueError(f"{file.name} probability 0-1 aralığı dışında değer içeriyor.")

        duplicate_count = int(df["Variant_ID"].duplicated().sum())

        print(f"{panel}")
        print(f"  file: {file.name}")
        print(f"  rows: {len(df)}")
        print(f"  threshold: {unique_thresholds[0]}")
        print(f"  label counts: {df['Label'].value_counts().to_dict()}")
        print(f"  duplicate Variant_ID within file: {duplicate_count}")
        print(f"  probability min/max: {df['pathogenic_probability'].min():.6f} / {df['pathogenic_probability'].max():.6f}")
        print()

        seen_panels[panel] = file
        frames.append(df)

    missing_panels = [p for p in EXPECTED_PANELS if p not in seen_panels]
    if missing_panels:
        raise ValueError(f"Eksik panel dosyaları: {missing_panels}")

    combined = pd.concat(frames, ignore_index=True)

    print("=== Combined ===")
    print("rows:", len(combined))
    print("panel counts:", combined["Panel"].value_counts().to_dict())
    print("label counts:", combined["Label"].value_counts().to_dict())
    print("global duplicate Variant_ID:", int(combined["Variant_ID"].duplicated().sum()))

    if args.out_combined:
        out_path = Path(args.out_combined)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_path, index=False)
        print(f"\nCombined dosya kaydedildi: {out_path}")

    print("\n✅ Audit başarılı. Dosyalar temel format kontrollerinden geçti.")


if __name__ == "__main__":
    main()