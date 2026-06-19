from __future__ import annotations

import argparse
import json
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
    f1_from_precision_recall,
    mcc_prior_from_rates,
    optimize_panel,
    source_columns,
    weights_from_json,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALIGNED = ROOT / "pdr_artifacts_son" / "tables" / "pdr_son_tree_aligned_probabilities_transformed.csv"
DEFAULT_SEED_WEIGHTS = ROOT / "pdr_artifacts_son" / "tables" / "pdr_deep_weightopt_best_balanced_panel_metrics.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leave-one-fold-out validation for PDR weight optimization.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None)
    parser.add_argument("--aligned", default=str(DEFAULT_ALIGNED))
    parser.add_argument("--seed-panel-metrics", default=str(DEFAULT_SEED_WEIGHTS))
    parser.add_argument("--objective", default="mcc_prior_80", choices=["f1", "f1_prior_80", "mcc_prior_80"])
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026061824)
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
    out = {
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
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        out["pr_auc"] = np.nan
        out["roc_auc"] = np.nan
    return out


def load_seed_weights(path: Path, sources: list[str]) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    output: dict[str, np.ndarray] = {}
    if {"panel", "weights_json"}.issubset(df.columns):
        for _, row in df.iterrows():
            output[str(row["panel"])] = weights_from_json(str(row["weights_json"]), sources)
    return output


def summarize_panel_predictions(panel_name: str, predictions: pd.DataFrame) -> dict[str, Any]:
    y_true = predictions["y_true"].to_numpy(dtype=int)
    y_prob = predictions["y_prob"].to_numpy(dtype=float)
    y_pred = predictions["y_pred"].to_numpy(dtype=int)
    return {
        "panel": panel_name,
        "rows": int(len(predictions)),
        **metrics_from_prediction(y_true, y_prob, y_pred),
    }


def summarize_macro(panel_df: pd.DataFrame) -> dict[str, Any]:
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
    out: dict[str, Any] = {
        "scope": "macro_equal_panel",
        "rows": int(panel_df["rows"].sum()),
        "tn": int(panel_df["tn"].sum()),
        "fp": int(panel_df["fp"].sum()),
        "fn": int(panel_df["fn"].sum()),
        "tp": int(panel_df["tp"].sum()),
    }
    for col in metric_cols:
        out[col] = float(panel_df[col].mean())
    return out


def main() -> None:
    args = parse_args()
    aligned_path = Path(args.aligned)
    if not aligned_path.is_absolute():
        aligned_path = ROOT / aligned_path
    seed_path = Path(args.seed_panel_metrics)
    if not seed_path.is_absolute():
        seed_path = ROOT / seed_path

    df = pd.read_csv(aligned_path)
    sources = source_columns(df)
    seed_weights = load_seed_weights(seed_path, sources)

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}_pdr_lofo_weightopt"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(run_dir)
    run_dir.mkdir(parents=True)

    fold_rows = []
    prediction_parts = []
    for panel_index, panel_name in enumerate(PANEL_ORDER):
        panel_df = df[df["panel"].eq(panel_name)].copy().sort_values(["fold", "variant_id"])
        for fold_index, fold in enumerate(sorted(panel_df["fold"].unique())):
            train = panel_df[~panel_df["fold"].eq(fold)].copy()
            valid = panel_df[panel_df["fold"].eq(fold)].copy()
            result = optimize_panel(
                train,
                sources,
                args.objective,
                seed=args.seed + panel_index * 100 + fold_index,
                maxiter=80,
                popsize=10,
                samples=args.samples,
                seed_weights=seed_weights.get(panel_name),
            )
            weights = result["weights"]
            threshold = float(result["metrics"]["threshold"])
            y_prob = np.sum(valid[sources].to_numpy(dtype=float) * weights[None, :], axis=1)
            y_pred = (y_prob >= threshold).astype(int)
            valid_metrics = metrics_from_prediction(valid["y_true"].to_numpy(dtype=int), y_prob, y_pred)
            fold_rows.append(
                {
                    "panel": panel_name,
                    "heldout_fold": int(fold),
                    "train_rows": int(len(train)),
                    "valid_rows": int(len(valid)),
                    "objective": args.objective,
                    "threshold_from_train_folds": threshold,
                    "weights_json": json.dumps({source: float(weight) for source, weight in zip(sources, weights)}, sort_keys=True),
                    "compact_weights_json": json.dumps(
                        {source: float(weight) for source, weight in zip(sources, weights) if weight >= 0.005},
                        sort_keys=True,
                    ),
                    **valid_metrics,
                }
            )
            pred = valid[["panel", "fold", "variant_id", "y_true"]].copy()
            pred["objective"] = args.objective
            pred["threshold_from_train_folds"] = threshold
            pred["y_prob"] = y_prob
            pred["y_pred"] = y_pred
            prediction_parts.append(pred)

    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.concat(prediction_parts, ignore_index=True)
    panel_summary = pd.DataFrame(
        [
            summarize_panel_predictions(panel_name, pred_df[pred_df["panel"].eq(panel_name)])
            for panel_name in PANEL_ORDER
        ]
    )
    macro_summary = pd.DataFrame([summarize_macro(panel_summary)])

    fold_df.to_csv(run_dir / "fold_holdout_metrics.csv", index=False)
    pred_df.to_csv(run_dir / "fold_holdout_predictions.csv", index=False)
    panel_summary.to_csv(run_dir / "panel_holdout_summary.csv", index=False)
    macro_summary.to_csv(run_dir / "summary_holdout_macro.csv", index=False)
    params = {
        "run_id": run_id,
        "aligned_predictions": str(aligned_path),
        "seed_panel_metrics": str(seed_path),
        "objective": args.objective,
        "samples": args.samples,
        "seed": args.seed,
        "validation": "leave-one-fold-out; weights and thresholds selected on all other folds, evaluated on held-out fold",
        "sources": sources,
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    print(run_dir)
    print(macro_summary.to_string(index=False))
    print(panel_summary.to_string(index=False))


if __name__ == "__main__":
    main()
