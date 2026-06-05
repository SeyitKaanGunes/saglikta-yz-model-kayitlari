from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score


INPUT = Path("run9_blend_v2_v3_v6_v8/blend_oof_predictions.csv")
OUT_DIR = Path("run14_v9_calibration")


def expected_calibration_error(y, prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(prob, bins) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    ece = 0.0
    rows = []

    for b in range(n_bins):
        idx = bin_ids == b
        if idx.sum() == 0:
            continue

        bin_conf = prob[idx].mean()
        bin_acc = y[idx].mean()
        bin_weight = idx.mean()
        ece += bin_weight * abs(bin_acc - bin_conf)

        rows.append({
            "bin": b,
            "bin_left": bins[b],
            "bin_right": bins[b + 1],
            "rows": int(idx.sum()),
            "mean_probability": float(bin_conf),
            "true_positive_rate": float(bin_acc),
            "abs_gap": float(abs(bin_acc - bin_conf)),
        })

    return float(ece), pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)

    required = ["Panel", "Label", "blend_probability", "blend_label", "threshold"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar: {missing}")

    summary_rows = []
    all_bin_rows = []

    for panel, p in df.groupby("Panel"):
        y = p["Label"].astype(int).values
        prob = p["blend_probability"].values
        pred = p["blend_label"].astype(int).values
        threshold = float(p["threshold"].iloc[0])

        ece, bin_df = expected_calibration_error(y, prob, n_bins=10)
        bin_df["Panel"] = panel
        all_bin_rows.append(bin_df)

        distance = np.abs(prob - threshold)

        summary_rows.append({
            "Panel": panel,
            "rows": len(p),
            "threshold": threshold,
            "brier_score": brier_score_loss(y, prob),
            "ece_10_bins": ece,
            "roc_auc": roc_auc_score(y, prob),
            "pr_auc": average_precision_score(y, prob),
            "mean_probability": prob.mean(),
            "true_positive_rate": y.mean(),
            "pred_positive_rate": pred.mean(),
            "within_0_025_of_threshold": int((distance <= 0.025).sum()),
            "within_0_05_of_threshold": int((distance <= 0.05).sum()),
            "within_0_10_of_threshold": int((distance <= 0.10).sum()),
        })

    summary = pd.DataFrame(summary_rows).sort_values("Panel")
    bins = pd.concat(all_bin_rows, ignore_index=True)

    summary.to_csv(OUT_DIR / "v9_calibration_summary.csv", index=False)
    bins.to_csv(OUT_DIR / "v9_calibration_bins.csv", index=False)

    print("\n=== V9 CALIBRATION SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== V9 CALIBRATION BINS ===")
    print(bins.to_string(index=False))

    print("\nKaydedildi:")
    print(OUT_DIR / "v9_calibration_summary.csv")
    print(OUT_DIR / "v9_calibration_bins.csv")


if __name__ == "__main__":
    main()