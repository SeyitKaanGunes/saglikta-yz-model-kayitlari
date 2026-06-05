import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)

from train_baseline_catboost import (
    PANEL_ORDER,
    TARGET_TEST_COUNTS,
    weights_for_target_prevalence,
)


V2_OOF = Path(r"run2_missing_experiments\v2_c_drop_90_missing\oof_predictions.csv")
V3_OOF = Path(r"run3_catboost_experiments\v3_05_sqrt_balanced\oof_predictions.csv")


def metric_dict(y_true, probs, threshold=None, pred=None, sample_weight=None):
    if pred is None:
        pred = (probs >= threshold).astype(int)

    return {
        "f1": float(f1_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "recall": float(recall_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred, sample_weight=sample_weight)),
        "roc_auc": float(roc_auc_score(y_true, probs, sample_weight=sample_weight)),
        "pr_auc": float(average_precision_score(y_true, probs, sample_weight=sample_weight)),
    }


def best_threshold_for_weighted_f1(y, probs, weights):
    best = {
        "threshold": 0.5,
        "f1": -1.0,
    }

    for threshold in np.linspace(0.05, 0.95, 181):
        pred = (probs >= threshold).astype(int)
        f1 = f1_score(y, pred, sample_weight=weights, zero_division=0)

        if f1 > best["f1"]:
            best = {
                "threshold": float(threshold),
                "f1": float(f1),
            }

    return best


def panel_target_weights(panel_df):
    y = panel_df["Label"].astype(int).values

    panel = str(panel_df["Panel"].iloc[0])
    pos = TARGET_TEST_COUNTS[panel]["pos"]
    neg = TARGET_TEST_COUNTS[panel]["neg"]
    target_prev = pos / (pos + neg)

    return weights_for_target_prevalence(y, target_prev)


def build_global_target_weights(df):
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_panel = df.loc[idx, "Label"].astype(int).values

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)

        weights[idx] = weights_for_target_prevalence(y_panel, target_prev)

    return weights


def main():
    v2 = pd.read_csv(V2_OOF)
    v3 = pd.read_csv(V3_OOF)

    key_cols = ["Variant_ID", "Panel", "Label"]

    v2 = v2[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_v2"}
    )
    v3 = v3[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_v3"}
    )

    df = v2.merge(v3, on=key_cols, how="inner")

    if len(df) != len(v2) or len(df) != len(v3):
        raise ValueError("v2 ve v3 OOF dosyaları birebir eşleşmedi.")

    panel_best = {}
    frames = []

    print("\n=== PANEL BAZLI BLEND ARAMASI ===\n")

    for panel in PANEL_ORDER:
        p = df[df["Panel"] == panel].copy()
        y = p["Label"].astype(int).values
        weights = panel_target_weights(p)

        best = {
            "alpha_v3": None,
            "threshold": None,
            "target_weighted_f1": -1.0,
            "target_weighted_mcc": None,
            "unweighted_f1": None,
            "unweighted_mcc": None,
        }

        for alpha in np.linspace(0.0, 1.0, 21):
            probs = alpha * p["prob_v3"].values + (1.0 - alpha) * p["prob_v2"].values

            threshold_info = best_threshold_for_weighted_f1(y, probs, weights)
            threshold = threshold_info["threshold"]

            weighted_metrics = metric_dict(
                y,
                probs,
                threshold=threshold,
                sample_weight=weights,
            )
            unweighted_metrics = metric_dict(
                y,
                probs,
                threshold=threshold,
            )

            if weighted_metrics["f1"] > best["target_weighted_f1"]:
                best = {
                    "alpha_v3": float(alpha),
                    "alpha_v2": float(1.0 - alpha),
                    "threshold": float(threshold),
                    "target_weighted_f1": weighted_metrics["f1"],
                    "target_weighted_mcc": weighted_metrics["mcc"],
                    "unweighted_f1": unweighted_metrics["f1"],
                    "unweighted_mcc": unweighted_metrics["mcc"],
                    "precision": unweighted_metrics["precision"],
                    "recall": unweighted_metrics["recall"],
                }

        panel_best[panel] = best

        alpha = best["alpha_v3"]
        threshold = best["threshold"]
        p["blend_probability"] = alpha * p["prob_v3"] + (1.0 - alpha) * p["prob_v2"]
        p["threshold"] = threshold
        p["blend_label"] = (p["blend_probability"] >= threshold).astype(int)
        p["alpha_v3"] = alpha
        p["alpha_v2"] = 1.0 - alpha

        frames.append(p)

        print(
            f"{panel} | "
            f"alpha_v3={best['alpha_v3']:.2f}, "
            f"alpha_v2={best['alpha_v2']:.2f}, "
            f"threshold={best['threshold']:.3f}, "
            f"weighted_f1={best['target_weighted_f1']:.4f}, "
            f"weighted_mcc={best['target_weighted_mcc']:.4f}, "
            f"unweighted_f1={best['unweighted_f1']:.4f}, "
            f"precision={best['precision']:.4f}, "
            f"recall={best['recall']:.4f}"
        )

    blend_df = pd.concat(frames, ignore_index=True)

    y_all = blend_df["Label"].astype(int).values
    probs_all = blend_df["blend_probability"].values
    preds_all = blend_df["blend_label"].values
    weights_all = build_global_target_weights(blend_df)

    overall_unweighted = metric_dict(y_all, probs_all, pred=preds_all)
    overall_weighted = metric_dict(y_all, probs_all, pred=preds_all, sample_weight=weights_all)

    result = {
        "panel_best": panel_best,
        "overall_unweighted": overall_unweighted,
        "overall_target_weighted": overall_weighted,
    }

    out_dir = Path("run4_blend_v2_v3")
    out_dir.mkdir(exist_ok=True)

    blend_df.to_csv(out_dir / "blend_oof_predictions.csv", index=False)

    with open(out_dir / "blend_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n=== V4 BLEND GENEL SONUÇ ===")
    print("\nUnweighted:")
    print(json.dumps(overall_unweighted, indent=2))

    print("\nTarget weighted:")
    print(json.dumps(overall_weighted, indent=2))

    print(f"\nKaydedildi: {out_dir / 'blend_metrics.json'}")


if __name__ == "__main__":
    main()