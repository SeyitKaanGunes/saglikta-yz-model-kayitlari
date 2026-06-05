import argparse
from pathlib import Path
import pandas as pd


PANEL_BLEND_CONFIG = {
    "MASTER": {
        "alpha_v2": 0.05,
        "alpha_v3": 0.05,
        "alpha_v6": 0.90,
        "threshold": 0.610,
    },
    "KANSER": {
        "alpha_v2": 0.80,
        "alpha_v3": 0.15,
        "alpha_v6": 0.05,
        "threshold": 0.725,
    },
    "PAH": {
        "alpha_v2": 0.15,
        "alpha_v3": 0.00,
        "alpha_v6": 0.85,
        "threshold": 0.555,
    },
    "CFTR": {
        "alpha_v2": 0.85,
        "alpha_v3": 0.10,
        "alpha_v6": 0.05,
        "threshold": 0.545,
    },
}


REQUIRED_COLUMNS = [
    "Variant_ID",
    "Panel",
    "pathogenic_probability",
]


def detect_panel(filename: str):
    upper = filename.upper()
    for panel in PANEL_BLEND_CONFIG:
        if panel in upper:
            return panel
    return None


def find_panel_file(pred_dir: Path, panel: str):
    matches = [
        p for p in pred_dir.glob("*.csv")
        if detect_panel(p.name) == panel
    ]

    if not matches:
        raise FileNotFoundError(f"{panel} için {pred_dir} içinde CSV bulunamadı.")

    if len(matches) > 1:
        print(f"[UYARI] {panel} için birden fazla dosya bulundu, ilki kullanılacak:")
        for m in matches:
            print(" -", m)

    return matches[0]


def read_pred_file(path: Path, prob_name: str):
    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} eksik kolonlar: {missing}")

    out = df[["Variant_ID", "Panel", "pathogenic_probability"]].copy()
    out = out.rename(columns={"pathogenic_probability": prob_name})

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-dir", required=True)
    parser.add_argument("--v3-dir", required=True)
    parser.add_argument("--v6-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    v2_dir = Path(args.v2_dir)
    v3_dir = Path(args.v3_dir)
    v6_dir = Path(args.v6_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_frames = []

    print("\n=== V7 blend prediction oluşturuluyor ===\n")

    for panel, cfg in PANEL_BLEND_CONFIG.items():
        v2_file = find_panel_file(v2_dir, panel)
        v3_file = find_panel_file(v3_dir, panel)
        v6_file = find_panel_file(v6_dir, panel)

        df2 = read_pred_file(v2_file, "prob_v2")
        df3 = read_pred_file(v3_file, "prob_v3")
        df6 = read_pred_file(v6_file, "prob_v6")

        df = df2.merge(df3, on=["Variant_ID", "Panel"], how="inner")
        df = df.merge(df6, on=["Variant_ID", "Panel"], how="inner")

        if len(df) != len(df2) or len(df) != len(df3) or len(df) != len(df6):
            raise ValueError(f"{panel}: v2/v3/v6 dosyaları birebir eşleşmedi.")

        df["pathogenic_probability"] = (
            cfg["alpha_v2"] * df["prob_v2"]
            + cfg["alpha_v3"] * df["prob_v3"]
            + cfg["alpha_v6"] * df["prob_v6"]
        )

        df["threshold"] = cfg["threshold"]
        df["Label"] = (df["pathogenic_probability"] >= df["threshold"]).astype(int)

        df["alpha_v2"] = cfg["alpha_v2"]
        df["alpha_v3"] = cfg["alpha_v3"]
        df["alpha_v6"] = cfg["alpha_v6"]

        # Ana çıktı: debug kolonlarıyla beraber saklıyoruz.
        out_file = out_dir / f"pred_{panel}.csv"
        df.to_csv(out_file, index=False)

        all_frames.append(df)

        print(f"{panel}")
        print(f"  v2: {v2_file}")
        print(f"  v3: {v3_file}")
        print(f"  v6: {v6_file}")
        print(f"  out: {out_file}")
        print(f"  alpha_v2={cfg['alpha_v2']}, alpha_v3={cfg['alpha_v3']}, alpha_v6={cfg['alpha_v6']}")
        print(f"  threshold={cfg['threshold']}")
        print(f"  rows={len(df)}")
        print(f"  label counts={df['Label'].value_counts().to_dict()}")
        print(f"  probability min/max={df['pathogenic_probability'].min():.6f} / {df['pathogenic_probability'].max():.6f}")
        print()

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(out_dir / "v7_blend_combined_debug.csv", index=False)

    print("=== Combined ===")
    print("rows:", len(combined))
    print("panel counts:", combined["Panel"].value_counts().to_dict())
    print("label counts:", combined["Label"].value_counts().to_dict())
    print("global duplicate Variant_ID:", int(combined["Variant_ID"].duplicated().sum()))
    print("\n✅ V7 blend prediction tamamlandı.")


if __name__ == "__main__":
    main()