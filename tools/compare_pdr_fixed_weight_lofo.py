from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from optimize_pdr_blend_weights import (
    PANEL_ORDER,
    PRIOR_POSITIVE_RATE,
    best_threshold_fast,
    f1_from_precision_recall,
    mcc_prior_from_rates,
    source_columns,
    weights_from_json,
)


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "pdr_artifacts_son"
DEFAULT_ALIGNED = ARTIFACT / "tables" / "pdr_son_tree_aligned_probabilities_transformed.csv"


CANDIDATES = {
    "son_normal_f1": ARTIFACT / "tables" / "pdr_son_normal_f1_panel_metrics.csv",
    "transform_weightopt_f1": ARTIFACT / "tables" / "pdr_weightopt_transforms_best_normal_f1_panel_metrics.csv",
    "transform_weightopt_mcc_prior_80": ARTIFACT / "tables" / "pdr_weightopt_transforms_best_mccprior_panel_metrics.csv",
    "deep_weightopt_f1": ARTIFACT / "tables" / "pdr_deep_weightopt_panel_metrics_f1.csv",
    "deep_weightopt_mcc_prior_80": ARTIFACT / "tables" / "pdr_deep_weightopt_best_balanced_panel_metrics.csv",
    "deep_weightopt_f1_prior_80": ARTIFACT / "tables" / "pdr_deep_weightopt_panel_metrics_f1prior.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare fixed PDR blend weights with leave-one-fold-out thresholding.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None)
    parser.add_argument("--aligned", default=str(DEFAULT_ALIGNED))
    parser.add_argument("--objective", default="mcc_prior_80", choices=["f1", "f1_prior_80", "mcc_prior_80"])
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def specificity_from_counts(tn: int, fp: int) -> float:
    return float(tn / (tn + fp)) if (tn + fp) else 0.0


def precision_prior_from_rates(recall: float, specificity: float) -> float:
    numerator = recall * PRIOR_POSITIVE_RATE
    denominator = numerator + (1.0 - specificity) * (1.0 - PRIOR_POSITIVE_RATE)
    return float(numerator / denominator) if denominator > 0 else 0.0


def metrics_from_prediction(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    specificity = specificity_from_counts(int(tn), int(fp))
    precision_prior = precision_prior_from_rates(recall, specificity)
    result = {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": recall,
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "precision_prior_80": precision_prior,
        "f1_prior_80": f1_from_precision_recall(precision_prior, recall),
        "mcc_prior_80": mcc_prior_from_rates(recall, specificity),
        "specificity_prior_80": specificity,
        "recall_prior_80": recall,
    }
    if len(np.unique(y_true)) == 2:
        result["pr_auc"] = float(average_precision_score(y_true, y_prob))
        result["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        result["pr_auc"] = math.nan
        result["roc_auc"] = math.nan
    return result


def load_candidate_weights(path: Path, sources: list[str]) -> dict[str, np.ndarray]:
    df = pd.read_csv(path)
    if not {"panel", "weights_json"}.issubset(df.columns):
        raise ValueError(f"{path} must contain panel and weights_json")
    output: dict[str, np.ndarray] = {}
    for _, row in df.iterrows():
        output[str(row["panel"])] = weights_from_json(str(row["weights_json"]), sources)
    missing = sorted(set(PANEL_ORDER) - set(output))
    if missing:
        raise ValueError(f"{path} missing panels: {missing}")
    return output


def summarize_panel(candidate: str, panel_name: str, predictions: pd.DataFrame) -> dict[str, Any]:
    y_true = predictions["y_true"].to_numpy(dtype=int)
    y_prob = predictions["y_prob"].to_numpy(dtype=float)
    y_pred = predictions["y_pred"].to_numpy(dtype=int)
    return {
        "candidate": candidate,
        "panel": panel_name,
        "rows": int(len(predictions)),
        **metrics_from_prediction(y_true, y_prob, y_pred),
    }


def summarize_macro(candidate: str, panel_df: pd.DataFrame) -> dict[str, Any]:
    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "mcc",
        "precision_prior_80",
        "f1_prior_80",
        "mcc_prior_80",
        "specificity_prior_80",
        "recall_prior_80",
        "pr_auc",
        "roc_auc",
    ]
    result: dict[str, Any] = {
        "candidate": candidate,
        "scope": "macro_equal_panel",
        "rows": int(panel_df["rows"].sum()),
        "tn": int(panel_df["tn"].sum()),
        "fp": int(panel_df["fp"].sum()),
        "fn": int(panel_df["fn"].sum()),
        "tp": int(panel_df["tp"].sum()),
    }
    for col in metric_cols:
        result[col] = float(panel_df[col].mean())
    return result


def evaluate_candidate(
    candidate: str,
    weights_by_panel: dict[str, np.ndarray],
    df: pd.DataFrame,
    sources: list[str],
    objective: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict[str, Any]] = []
    prediction_parts: list[pd.DataFrame] = []
    for panel_name in PANEL_ORDER:
        panel_df = df[df["panel"].eq(panel_name)].copy().sort_values(["fold", "variant_id"])
        weights = weights_by_panel[panel_name]
        for fold in sorted(panel_df["fold"].unique()):
            train = panel_df[~panel_df["fold"].eq(fold)].copy()
            valid = panel_df[panel_df["fold"].eq(fold)].copy()
            train_prob = np.sum(train[sources].to_numpy(dtype=float) * weights[None, :], axis=1)
            valid_prob = np.sum(valid[sources].to_numpy(dtype=float) * weights[None, :], axis=1)
            threshold = float(best_threshold_fast(train["y_true"].to_numpy(dtype=int), train_prob, objective)["threshold"])
            valid_pred = (valid_prob >= threshold).astype(int)
            fold_rows.append(
                {
                    "candidate": candidate,
                    "panel": panel_name,
                    "heldout_fold": int(fold),
                    "threshold_from_train_folds": threshold,
                    "valid_rows": int(len(valid)),
                    **metrics_from_prediction(valid["y_true"].to_numpy(dtype=int), valid_prob, valid_pred),
                }
            )
            pred = valid[["panel", "fold", "variant_id", "y_true"]].copy()
            pred["candidate"] = candidate
            pred["threshold_from_train_folds"] = threshold
            pred["y_prob"] = valid_prob
            pred["y_pred"] = valid_pred
            prediction_parts.append(pred)

    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.concat(prediction_parts, ignore_index=True)
    panel_summary = pd.DataFrame(
        [
            summarize_panel(candidate, panel_name, pred_df[pred_df["panel"].eq(panel_name)])
            for panel_name in PANEL_ORDER
        ]
    )
    return fold_df, panel_summary, pred_df


def main() -> None:
    args = parse_args()
    aligned_path = Path(args.aligned)
    if not aligned_path.is_absolute():
        aligned_path = ROOT / aligned_path
    df = pd.read_csv(aligned_path)
    sources = source_columns(df)

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}_pdr_fixed_weight_lofo"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(run_dir)
    run_dir.mkdir(parents=True)

    all_folds = []
    all_panels = []
    all_predictions = []
    for candidate, path in CANDIDATES.items():
        weights = load_candidate_weights(path, sources)
        fold_df, panel_df, pred_df = evaluate_candidate(candidate, weights, df, sources, args.objective)
        all_folds.append(fold_df)
        all_panels.append(panel_df)
        all_predictions.append(pred_df)

    fold_all = pd.concat(all_folds, ignore_index=True)
    panel_all = pd.concat(all_panels, ignore_index=True)
    summary = pd.DataFrame(
        [
            summarize_macro(candidate, panel_all[panel_all["candidate"].eq(candidate)])
            for candidate in CANDIDATES
        ]
    ).sort_values(["f1", "f1_prior_80", "mcc_prior_80"], ascending=False)
    predictions = pd.concat(all_predictions, ignore_index=True)

    fold_all.to_csv(run_dir / "fixed_weight_lofo_fold_metrics.csv", index=False)
    panel_all.to_csv(run_dir / "fixed_weight_lofo_panel_summary.csv", index=False)
    summary.to_csv(run_dir / "fixed_weight_lofo_summary.csv", index=False)
    predictions.to_csv(run_dir / "fixed_weight_lofo_predictions.csv", index=False)
    params = {
        "run_id": run_id,
        "aligned_predictions": str(aligned_path),
        "objective": args.objective,
        "protocol": "fixed panel weights, threshold selected on train folds, evaluated on held-out fold",
        "candidates": {name: str(path) for name, path in CANDIDATES.items()},
        "sources": sources,
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    print(run_dir)
    print(summary.to_string(index=False))
    print(panel_all.sort_values(["candidate", "panel"]).to_string(index=False))


if __name__ == "__main__":
    main()
