import argparse
import json
from pathlib import Path
import joblib

import numpy as np
import pandas as pd

from train_baseline_catboost import prepare_X_y


def detect_panel(filename: str):
    upper = filename.upper()
    for panel in ["MASTER", "KANSER", "PAH", "CFTR"]:
        if panel in upper:
            return panel
    return "UNKNOWN"


def prepare_prediction_frame(file_path: Path, metadata):
    df = pd.read_csv(file_path)

    if "Panel" not in df.columns:
        df["Panel"] = detect_panel(file_path.name)

    if "Variant_ID" not in df.columns:
        df["Variant_ID"] = [f"ROW_{i:06d}" for i in range(len(df))]

    # prepare_X_y Label bekleyebilir; test dosyasında yoksa dummy ekliyoruz.
    if "Label" not in df.columns:
        df["Label"] = 0

    variant_ids = df["Variant_ID"].copy()
    panels = df["Panel"].copy()

    X, _, _, _ = prepare_X_y(df)

    feature_cols = metadata["feature_cols"]

    for col in feature_cols:
        if col not in X.columns:
            X[col] = np.nan

    X = X[feature_cols].copy()

    return variant_ids, panels, X


def predict_one_file(model, metadata, input_file: Path, output_file: Path):
    variant_ids, panels, X = prepare_prediction_frame(input_file, metadata)

    probs = model.predict_proba(X)[:, 1]

    out = pd.DataFrame({
        "Variant_ID": variant_ids,
        "Panel": panels,
        "pathogenic_probability": probs,
        "threshold": 0.5,
        "Label": (probs >= 0.5).astype(int),
    })

    output_file.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_file, index=False)

    print(f"{input_file.name} -> {output_file}")
    print("  rows:", len(out))
    print("  label counts:", out["Label"].value_counts().to_dict())
    print("  probability min/max:", f"{out['pathogenic_probability'].min():.6f}", "/", f"{out['pathogenic_probability'].max():.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    with open(args.metadata, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model = joblib.load(args.model)

    if args.input:
        if not args.output:
            raise ValueError("--input kullanıldıysa --output da verilmelidir.")

        predict_one_file(
            model=model,
            metadata=metadata,
            input_file=Path(args.input),
            output_file=Path(args.output),
        )
        return

    if args.input_dir:
        if not args.output_dir:
            raise ValueError("--input-dir kullanıldıysa --output-dir da verilmelidir.")

        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        files = sorted(input_dir.glob("*.csv"))

        if not files:
            raise FileNotFoundError(f"CSV bulunamadı: {input_dir}")

        for file in files:
            panel = detect_panel(file.name)
            out_file = output_dir / f"pred_{panel}.csv"
            predict_one_file(
                model=model,
                metadata=metadata,
                input_file=file,
                output_file=out_file,
            )
        return

    raise ValueError("--input veya --input-dir verilmelidir.")


if __name__ == "__main__":
    main()