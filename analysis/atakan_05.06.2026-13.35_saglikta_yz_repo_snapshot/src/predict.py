#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Eğitilmiş CatBoost modeli ile panel CSV tahmini üretir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool


PANEL_ORDER = ["MASTER", "KANSER", "PAH", "CFTR"]


def infer_panel_from_filename(path: Path) -> str:
    name = path.name.upper()
    for panel in PANEL_ORDER:
        if panel in name:
            return panel
    raise ValueError(f"Panel adı dosya adından anlaşılamadı: {path.name}")


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "AA_1" in out.columns and "AA_2" in out.columns:
        out["AA_pair"] = (
            out["AA_1"].astype("string").fillna("__MISSING__")
            + ">"
            + out["AA_2"].astype("string").fillna("__MISSING__")
        )

    for a, b, new in [
        ("CAT_3", "CAT_4", "CAT_34_pair"),
        ("CAT_4", "CAT_5", "CAT_45_pair"),
        ("CAT_3", "CAT_5", "CAT_35_pair"),
    ]:
        if a in out.columns and b in out.columns:
            out[new] = (
                out[a].astype("string").fillna("__MISSING__")
                + "|"
                + out[b].astype("string").fillna("__MISSING__")
            )

    for prefix in ["AL_", "EK_", "CAT_", "AA_"]:
        cols = [c for c in out.columns if c.startswith(prefix)]
        if not cols:
            continue

        clean_prefix = prefix[:-1]
        out[f"{clean_prefix}_missing_count"] = out[cols].isna().sum(axis=1)
        out[f"{clean_prefix}_missing_rate"] = out[cols].isna().mean(axis=1)

        num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(out[c])]
        if num_cols:
            vals = out[num_cols]
            out[f"{clean_prefix}_num_mean"] = vals.mean(axis=1)
            out[f"{clean_prefix}_num_std"] = vals.std(axis=1)
            out[f"{clean_prefix}_num_min"] = vals.min(axis=1)
            out[f"{clean_prefix}_num_max"] = vals.max(axis=1)
            out[f"{clean_prefix}_num_nonzero_count"] = (vals.fillna(0) != 0).sum(axis=1)

    return out


def prepare_X(df: pd.DataFrame, feature_cols, cat_cols):
    df_fe = add_engineered_features(df)
    X = df_fe.copy()

    for c in feature_cols:
        if c not in X.columns:
            X[c] = np.nan

    X = X[feature_cols].copy()

    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].astype("string").fillna("__MISSING__").astype(str)

    cat_idx = [X.columns.get_loc(c) for c in cat_cols if c in X.columns]
    return X, cat_idx


def predict_one(model, metadata, input_path: Path, output_path: Path):
    panel = infer_panel_from_filename(input_path)
    df = pd.read_csv(input_path)
    if "Variant_ID" not in df.columns:
        raise ValueError(f"{input_path.name} içinde Variant_ID kolonu yok.")

    df["Panel"] = panel

    X, cat_idx = prepare_X(df, metadata["feature_cols"], metadata["cat_cols"])
    probs = model.predict_proba(Pool(X, cat_features=cat_idx))[:, 1]

    threshold = metadata.get("thresholds", {}).get("panel_target_prevalence", {}).get(
        panel,
        metadata.get("thresholds", {}).get("global_train_f1_best", 0.5),
    )
    pred = (probs >= threshold).astype(int)

    out = pd.DataFrame({
        "Variant_ID": df["Variant_ID"],
        "Panel": panel,
        "pathogenic_probability": probs,
        "threshold": threshold,
        "Label": pred,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="catboost_all_panels.cbm")
    parser.add_argument("--metadata", required=True, help="metadata.json")
    parser.add_argument("--input", help="Tek CSV dosyası")
    parser.add_argument("--output", help="Tek çıktı CSV dosyası")
    parser.add_argument("--input-dir", help="Birden fazla test CSV'nin bulunduğu klasör")
    parser.add_argument("--output-dir", help="Çıktı klasörü")
    args = parser.parse_args()

    with open(args.metadata, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model = CatBoostClassifier()
    model.load_model(args.model)

    if args.input:
        if not args.output:
            raise ValueError("--input kullanıldığında --output da verilmelidir.")
        out_path = predict_one(model, metadata, Path(args.input), Path(args.output))
        print(f"Yazıldı: {out_path}")
        return

    if args.input_dir:
        if not args.output_dir:
            raise ValueError("--input-dir kullanıldığında --output-dir da verilmelidir.")
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        paths = sorted(input_dir.glob("*.csv"))
        if not paths:
            raise FileNotFoundError(f"CSV bulunamadı: {input_dir}")

        for path in paths:
            panel = infer_panel_from_filename(path)
            out_path = output_dir / f"pred_{panel}.csv"
            predict_one(model, metadata, path, out_path)
            print(f"Yazıldı: {out_path}")
        return

    raise ValueError("--input veya --input-dir verilmelidir.")


if __name__ == "__main__":
    main()
