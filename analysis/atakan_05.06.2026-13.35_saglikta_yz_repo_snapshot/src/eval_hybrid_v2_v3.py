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

HYBRID_MODEL_BY_PANEL = {
    "MASTER": "v3",
    "KANSER": "v2",
    "PAH": "v3",
    "CFTR": "v2",
}

HYBRID_THRESHOLDS = {
    "MASTER": 0.735,
    "KANSER": 0.700,
    "PAH": 0.645,
    "CFTR": 0.525,
}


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


def build_target_weights(df):
    y = df["Label"].astype(int).values
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)
        weights[idx] = weights_for_target_prevalence(y[idx], target_prev)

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

    probs = []
    preds = []
    model_used = []
    thresholds = []

    for _, row in df.iterrows():
        panel = row["Panel"]
        chosen = HYBRID_MODEL_BY_PANEL[panel]
        threshold = HYBRID_THRESHOLDS[panel]

        if chosen == "v2":
            prob = row["prob_v2"]
        else:
            prob = row["prob_v3"]

        pred = int(prob >= threshold)

        probs.append(prob)
        preds.append(pred)
        model_used.append(chosen)
        thresholds.append(threshold)

    df["hybrid_probability"] = probs
    df["hybrid_label"] = preds
    df["model_used"] = model_used
    df["threshold"] = thresholds

    y = df["Label"].astype(int).values
    probs = df["hybrid_probability"].values
    preds = df["hybrid_label"].values
    weights = build_target_weights(df)

    overall = metric_dict(y, probs, pred=preds)
    weighted = metric_dict(y, probs, pred=preds, sample_weight=weights)

    panel_report = {}
    for panel in PANEL_ORDER:
        p = df[df["Panel"] == panel].copy()
        y_p = p["Label"].astype(int).values
        probs_p = p["hybrid_probability"].values
        preds_p = p["hybrid_label"].values

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)
        w_p = weights_for_target_prevalence(y_p, target_prev)

        panel_report[panel] = {
            "model_used": HYBRID_MODEL_BY_PANEL[panel],
            "threshold": HYBRID_THRESHOLDS[panel],
            "rows": int(len(p)),
            "label_counts": p["Label"].value_counts().to_dict(),
            "unweighted": metric_dict(y_p, probs_p, pred=preds_p),
            "target_weighted": metric_dict(y_p, probs_p, pred=preds_p, sample_weight=w_p),
            "pred_counts": p["hybrid_label"].value_counts().to_dict(),
        }

    out_dir = Path("run_hybrid_v2_v3")
    out_dir.mkdir(exist_ok=True)

    df.to_csv(out_dir / "hybrid_oof_predictions.csv", index=False)

    result = {
        "hybrid_model_by_panel": HYBRID_MODEL_BY_PANEL,
        "hybrid_thresholds": HYBRID_THRESHOLDS,
        "overall_unweighted": overall,
        "overall_target_weighted": weighted,
        "panel_report": panel_report,
    }

    with open(out_dir / "hybrid_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n=== HIBRIT GENEL SONUÇ ===")
    print("Unweighted:")
    print(json.dumps(overall, indent=2))
    print("\nTarget weighted:")
    print(json.dumps(weighted, indent=2))

    print("\n=== PANEL RAPORU ===")
    for panel, r in panel_report.items():
        print(
            panel,
            "| model:", r["model_used"],
            "| threshold:", r["threshold"],
            "| weighted_f1:", round(r["target_weighted"]["f1"], 4),
            "| weighted_mcc:", round(r["target_weighted"]["mcc"], 4),
            "| unweighted_f1:", round(r["unweighted"]["f1"], 4),
        )


if __name__ == "__main__":
    main()