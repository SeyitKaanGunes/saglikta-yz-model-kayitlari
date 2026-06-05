import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    confusion_matrix,
)


def safe_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "rows": int(len(y)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "pred_pos_rate": float(pred.mean()),
        "true_pos_rate": float(y.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="run9_blend_v2_v3_v6_v8/blend_oof_predictions.csv",
    )
    parser.add_argument(
        "--out-dir",
        default="run9_error_analysis",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    required = ["Variant_ID", "Panel", "Label", "blend_probability", "blend_label", "threshold"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar: {missing}")

    df["error_type"] = "TN"
    df.loc[(df["Label"] == 0) & (df["blend_label"] == 1), "error_type"] = "FP"
    df.loc[(df["Label"] == 1) & (df["blend_label"] == 0), "error_type"] = "FN"
    df.loc[(df["Label"] == 1) & (df["blend_label"] == 1), "error_type"] = "TP"

    # 1) Panel bazlı metrikler
    panel_rows = []
    for panel, p in df.groupby("Panel"):
        y = p["Label"].astype(int).values
        pred = p["blend_label"].astype(int).values
        row = {"Panel": panel}
        row.update(safe_metrics(y, pred))
        panel_rows.append(row)

    panel_metrics = pd.DataFrame(panel_rows).sort_values("Panel")
    panel_metrics.to_csv(out_dir / "panel_metrics.csv", index=False)

    # 2) Hata tipleri
    error_counts = (
        df.groupby(["Panel", "error_type"])
        .size()
        .reset_index(name="count")
        .sort_values(["Panel", "error_type"])
    )
    error_counts.to_csv(out_dir / "error_counts.csv", index=False)

    # 3) Olasılık bin analizi
    bins = np.linspace(0, 1, 11)
    df["prob_bin"] = pd.cut(df["blend_probability"], bins=bins, include_lowest=True)

    bin_rows = []
    for (panel, prob_bin), p in df.groupby(["Panel", "prob_bin"], observed=False):
        if len(p) == 0:
            continue
        bin_rows.append({
            "Panel": panel,
            "prob_bin": str(prob_bin),
            "rows": len(p),
            "true_pos_rate": p["Label"].mean(),
            "pred_pos_rate": p["blend_label"].mean(),
            "fp": int(((p["Label"] == 0) & (p["blend_label"] == 1)).sum()),
            "fn": int(((p["Label"] == 1) & (p["blend_label"] == 0)).sum()),
        })

    bin_report = pd.DataFrame(bin_rows)
    bin_report.to_csv(out_dir / "probability_bins.csv", index=False)

    # 4) Threshold hassasiyet analizi
    threshold_rows = []
    for panel, p in df.groupby("Panel"):
        y = p["Label"].astype(int).values
        probs = p["blend_probability"].values
        current_t = float(p["threshold"].iloc[0])

        for t in np.round(np.arange(max(0.05, current_t - 0.15), min(0.95, current_t + 0.151), 0.025), 3):
            pred = (probs >= t).astype(int)
            row = {
                "Panel": panel,
                "threshold": float(t),
                "current_threshold": current_t,
            }
            row.update(safe_metrics(y, pred))
            threshold_rows.append(row)

    threshold_report = pd.DataFrame(threshold_rows)
    threshold_report.to_csv(out_dir / "threshold_sensitivity.csv", index=False)

    # 5) En kararsız örnekler: threshold'a en yakın olanlar
    df["distance_to_threshold"] = (df["blend_probability"] - df["threshold"]).abs()
    uncertain = df.sort_values("distance_to_threshold").head(200)
    uncertain.to_csv(out_dir / "most_uncertain_200.csv", index=False)

    # 6) Hataları ayrı kaydet
    mistakes = df[df["error_type"].isin(["FP", "FN"])].copy()
    mistakes.to_csv(out_dir / "mistakes.csv", index=False)

    print("\n=== PANEL METRICS ===")
    print(panel_metrics.to_string(index=False))

    print("\n=== ERROR COUNTS ===")
    print(error_counts.to_string(index=False))

    print("\n=== THRESHOLD SENSITIVITY: her panel için en iyi 5 F1 ===")
    for panel, p in threshold_report.groupby("Panel"):
        top = p.sort_values(["f1", "mcc"], ascending=False).head(5)
        print(f"\n{panel}")
        print(top[["threshold", "f1", "precision", "recall", "mcc", "fp", "fn"]].to_string(index=False))

    print("\nDosyalar kaydedildi:")
    print(out_dir / "panel_metrics.csv")
    print(out_dir / "error_counts.csv")
    print(out_dir / "probability_bins.csv")
    print(out_dir / "threshold_sensitivity.csv")
    print(out_dir / "most_uncertain_200.csv")
    print(out_dir / "mistakes.csv")


if __name__ == "__main__":
    main()