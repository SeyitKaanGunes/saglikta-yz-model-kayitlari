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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALIGNED = ROOT / "pdr_artifacts_son" / "tables" / "pdr_son_tree_aligned_probabilities.csv"
DEFAULT_BASELINE = ROOT / "pdr_artifacts_son" / "tables" / "pdr_son_normal_f1_panel_metrics.csv"
PANEL_ORDER = ["MASTER", "KANSER", "PAH", "CFTR"]
PRIOR_POSITIVE_RATE = 0.80
OBJECTIVES = ["f1", "f1_prior_80", "mcc_prior_80"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continuous optimize panel blend weights and thresholds.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None)
    parser.add_argument("--aligned", default=str(DEFAULT_ALIGNED))
    parser.add_argument("--baseline-panel-metrics", default=str(DEFAULT_BASELINE))
    parser.add_argument("--objectives", default="f1,f1_prior_80,mcc_prior_80")
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--popsize", type=int, default=10)
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=20260618)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def source_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in {"panel", "fold", "variant_id", "y_true"}]


def weights_from_json(raw: str, sources: list[str]) -> np.ndarray:
    payload = json.loads(raw)
    weights = np.zeros(len(sources), dtype=float)
    source_index = {source: idx for idx, source in enumerate(sources)}
    for source, weight in payload.items():
        if source in source_index:
            weights[source_index[source]] = float(weight)
    if weights.sum() <= 0:
        weights[:] = 1.0 / len(sources)
    else:
        weights = weights / weights.sum()
    return weights


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    logits = logits - np.max(logits)
    exp = np.exp(logits)
    return exp / exp.sum()


def specificity_from_counts(tn: int, fp: int) -> float:
    return float(tn / (tn + fp)) if (tn + fp) else 0.0


def precision_prior_from_rates(recall: float, specificity: float) -> float:
    numerator = recall * PRIOR_POSITIVE_RATE
    denominator = numerator + (1.0 - specificity) * (1.0 - PRIOR_POSITIVE_RATE)
    return float(numerator / denominator) if denominator > 0 else 0.0


def f1_from_precision_recall(precision: float, recall: float) -> float:
    return float(2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0


def mcc_prior_from_rates(recall: float, specificity: float) -> float:
    tp = recall * PRIOR_POSITIVE_RATE
    fn = (1.0 - recall) * PRIOR_POSITIVE_RATE
    tn = specificity * (1.0 - PRIOR_POSITIVE_RATE)
    fp = (1.0 - specificity) * (1.0 - PRIOR_POSITIVE_RATE)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / denominator) if denominator else 0.0


def metric_row(y_true: np.ndarray, y_prob: np.ndarray, threshold: float | str) -> dict[str, Any]:
    y_pred = (y_prob >= float(threshold)).astype(int) if not isinstance(threshold, str) else y_prob.astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    specificity = specificity_from_counts(int(tn), int(fp))
    precision_prior = precision_prior_from_rates(recall, specificity)
    return {
        "threshold": threshold,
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
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def best_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, objective: str) -> dict[str, Any]:
    thresholds = np.unique(np.concatenate([np.array([0.0, 0.5, 1.0]), y_prob]))
    best: dict[str, Any] | None = None
    for threshold in thresholds:
        row = metric_row(y_true, y_prob, float(threshold))
        if best is None:
            best = row
            continue
        candidate_key = (
            row[objective],
            row["f1_prior_80"],
            row["mcc_prior_80"],
            row["f1"],
            row["specificity"],
            -row["fn"],
            -row["fp"],
        )
        best_key = (
            best[objective],
            best["f1_prior_80"],
            best["mcc_prior_80"],
            best["f1"],
            best["specificity"],
            -best["fn"],
            -best["fp"],
        )
        if candidate_key > best_key:
            best = row
    assert best is not None
    return best


def best_threshold_fast(y_true: np.ndarray, y_prob: np.ndarray, objective: str) -> dict[str, Any]:
    order = np.argsort(-y_prob, kind="mergesort")
    sorted_prob = y_prob[order]
    sorted_y = y_true[order].astype(int)
    pos_total = int(sorted_y.sum())
    neg_total = int(len(sorted_y) - pos_total)

    tp_raw = np.cumsum(sorted_y)
    fp_raw = np.cumsum(1 - sorted_y)
    last_for_threshold = np.r_[np.where(sorted_prob[:-1] != sorted_prob[1:])[0], len(sorted_prob) - 1]
    tp = tp_raw[last_for_threshold].astype(float)
    fp = fp_raw[last_for_threshold].astype(float)
    fn = pos_total - tp
    tn = neg_total - fp
    thresholds = sorted_prob[last_for_threshold]

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        specificity = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0)
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
        mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.divide(tp * tn - fp * fn, mcc_den, out=np.zeros_like(tp), where=mcc_den > 0)

        prior_precision_num = recall * PRIOR_POSITIVE_RATE
        prior_precision_den = prior_precision_num + (1.0 - specificity) * (1.0 - PRIOR_POSITIVE_RATE)
        precision_prior = np.divide(
            prior_precision_num,
            prior_precision_den,
            out=np.zeros_like(tp),
            where=prior_precision_den > 0,
        )
        f1_prior = np.divide(
            2 * precision_prior * recall,
            precision_prior + recall,
            out=np.zeros_like(tp),
            where=(precision_prior + recall) > 0,
        )
        prior_tp = recall * PRIOR_POSITIVE_RATE
        prior_fn = (1.0 - recall) * PRIOR_POSITIVE_RATE
        prior_tn = specificity * (1.0 - PRIOR_POSITIVE_RATE)
        prior_fp = (1.0 - specificity) * (1.0 - PRIOR_POSITIVE_RATE)
        prior_den = np.sqrt((prior_tp + prior_fp) * (prior_tp + prior_fn) * (prior_tn + prior_fp) * (prior_tn + prior_fn))
        mcc_prior = np.divide(
            prior_tp * prior_tn - prior_fp * prior_fn,
            prior_den,
            out=np.zeros_like(tp),
            where=prior_den > 0,
        )

    primary = {"f1": f1, "f1_prior_80": f1_prior, "mcc_prior_80": mcc_prior}[objective]
    order_key = np.lexsort((-fp, -fn, specificity, mcc_prior, f1_prior, f1, primary))
    idx = int(order_key[-1])
    return {
        "threshold": float(thresholds[idx]),
        "tn": int(tn[idx]),
        "fp": int(fp[idx]),
        "fn": int(fn[idx]),
        "tp": int(tp[idx]),
        "precision": float(precision[idx]),
        "recall": float(recall[idx]),
        "specificity": float(specificity[idx]),
        "f1": float(f1[idx]),
        "mcc": float(mcc[idx]),
        "precision_prior_80": float(precision_prior[idx]),
        "f1_prior_80": float(f1_prior[idx]),
        "mcc_prior_80": float(mcc_prior[idx]),
        "specificity_prior_80": float(specificity[idx]),
        "recall_prior_80": float(recall[idx]),
    }


def optimize_panel(
    group: pd.DataFrame,
    sources: list[str],
    objective: str,
    seed: int,
    maxiter: int,
    popsize: int,
    samples: int,
    seed_weights: np.ndarray | None,
) -> dict[str, Any]:
    X = group[sources].to_numpy(dtype=float)
    y = group["y_true"].to_numpy(dtype=int)
    n_sources = len(sources)
    rng = np.random.default_rng(seed)
    candidate_weights: list[np.ndarray] = []

    candidate_weights.extend(np.eye(n_sources))
    if seed_weights is not None:
        candidate_weights.append(seed_weights / seed_weights.sum())

    per_family = max(1, samples // 10)
    for alpha in [0.03, 0.08, 0.15, 0.30, 0.60, 1.0, 2.0, 5.0]:
        candidate_weights.extend(rng.dirichlet(np.full(n_sources, alpha), size=per_family))

    if seed_weights is not None:
        base = np.clip(seed_weights / seed_weights.sum(), 1e-6, 1.0)
        for concentration in [25.0, 75.0, 150.0]:
            candidate_weights.extend(rng.dirichlet(base * concentration + 1e-4, size=per_family))

    best_weights: np.ndarray | None = None
    best_prob: np.ndarray | None = None
    best_metrics: dict[str, Any] | None = None
    evaluated = 0
    for weights in candidate_weights:
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum()
        prob = np.sum(X * weights[None, :], axis=1)
        fast = best_threshold_fast(y, prob, objective)
        evaluated += 1
        if best_metrics is None:
            best_metrics = fast
            best_weights = weights
            best_prob = prob
            continue
        candidate_key = (
            fast[objective],
            fast["f1_prior_80"],
            fast["mcc_prior_80"],
            fast["f1"],
            fast["specificity"],
            -fast["fn"],
            -fast["fp"],
        )
        best_key = (
            best_metrics[objective],
            best_metrics["f1_prior_80"],
            best_metrics["mcc_prior_80"],
            best_metrics["f1"],
            best_metrics["specificity"],
            -best_metrics["fn"],
            -best_metrics["fp"],
        )
        if candidate_key > best_key:
            best_metrics = fast
            best_weights = weights
            best_prob = prob

    assert best_weights is not None
    assert best_prob is not None
    assert best_metrics is not None
    metrics = metric_row(y, best_prob, float(best_metrics["threshold"]))
    return {
        "weights": best_weights,
        "prob": best_prob,
        "metrics": metrics,
        "optimizer_fun": float(-best_metrics[objective]),
        "optimizer_success": True,
        "optimizer_message": "numpy_dirichlet_random_local_search",
        "optimizer_nit": int(maxiter),
        "optimizer_nfev": int(evaluated),
    }


def summarize(rows: pd.DataFrame, model_id: str, scope: str) -> dict[str, Any]:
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
        "model_id": model_id,
        "scope": scope,
        "rows": int(rows["rows"].sum()),
        "tn": int(rows["tn"].sum()),
        "fp": int(rows["fp"].sum()),
        "fn": int(rows["fn"].sum()),
        "tp": int(rows["tp"].sum()),
    }
    if scope == "macro_equal_panel":
        for col in metric_cols:
            out[col] = float(rows[col].mean())
        return out
    raise ValueError(scope)


def main() -> None:
    args = parse_args()
    objectives = [value.strip() for value in args.objectives.split(",") if value.strip()]
    unknown = sorted(set(objectives) - set(OBJECTIVES))
    if unknown:
        raise ValueError(f"Unknown objectives: {unknown}")

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}_pdr_weightopt"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    aligned_path = Path(args.aligned)
    if not aligned_path.is_absolute():
        aligned_path = ROOT / aligned_path
    df = pd.read_csv(aligned_path)
    sources = source_columns(df)
    baseline_path = Path(args.baseline_panel_metrics)
    if not baseline_path.is_absolute():
        baseline_path = ROOT / baseline_path
    baseline_weights: dict[str, np.ndarray] = {}
    if baseline_path.exists():
        baseline_df = pd.read_csv(baseline_path)
        if {"panel", "weights_json"}.issubset(baseline_df.columns):
            for _, row in baseline_df.iterrows():
                baseline_weights[str(row["panel"])] = weights_from_json(str(row["weights_json"]), sources)

    all_panel_rows: list[pd.DataFrame] = []
    all_predictions: list[pd.DataFrame] = []
    for objective_index, objective in enumerate(objectives):
        panel_rows = []
        prediction_parts = []
        for panel_index, panel_name in enumerate(PANEL_ORDER):
            group = df[df["panel"].eq(panel_name)].copy().sort_values(["fold", "variant_id"])
            result = optimize_panel(
                group,
                sources,
                objective,
                seed=args.seed + objective_index * 100 + panel_index,
                maxiter=args.maxiter,
                popsize=args.popsize,
                samples=args.samples,
                seed_weights=baseline_weights.get(panel_name),
            )
            weights = result["weights"]
            prob = result["prob"]
            metrics = result["metrics"]
            weight_payload = {source: float(weight) for source, weight in zip(sources, weights)}
            compact_weights = {source: float(weight) for source, weight in weight_payload.items() if weight >= 0.005}
            row = {
                "objective": objective,
                "panel": panel_name,
                "rows": int(len(group)),
                "candidate": "continuous_weight_optimization",
                "weights_json": json.dumps(weight_payload, sort_keys=True),
                "compact_weights_json": json.dumps(compact_weights, sort_keys=True),
                **metrics,
                "optimizer_fun": result["optimizer_fun"],
                "optimizer_success": result["optimizer_success"],
                "optimizer_message": result["optimizer_message"],
                "optimizer_nit": result["optimizer_nit"],
                "optimizer_nfev": result["optimizer_nfev"],
            }
            panel_rows.append(row)

            pred = group[["panel", "fold", "variant_id", "y_true"]].copy()
            pred["objective"] = objective
            pred["y_prob"] = prob
            pred["threshold"] = metrics["threshold"]
            pred["y_pred"] = (prob >= float(metrics["threshold"])).astype(int)
            pred["weights_json"] = row["weights_json"]
            prediction_parts.append(pred)

        panel_df = pd.DataFrame(panel_rows)
        panel_df.to_csv(run_dir / f"panel_metrics_{objective}.csv", index=False)
        pd.concat(prediction_parts, ignore_index=True).to_csv(run_dir / f"predictions_{objective}.csv", index=False)
        all_panel_rows.append(panel_df)
        all_predictions.append(pd.concat(prediction_parts, ignore_index=True))

    panel_all = pd.concat(all_panel_rows, ignore_index=True)
    pred_all = pd.concat(all_predictions, ignore_index=True)
    summary_rows = []
    for objective, group in panel_all.groupby("objective"):
        summary_rows.append(summarize(group, f"pdr_weightopt_{objective}", "macro_equal_panel"))
        summary_rows[-1]["objective"] = objective
    summary_df = pd.DataFrame(summary_rows).sort_values(["f1", "f1_prior_80", "mcc_prior_80"], ascending=False)

    panel_all.to_csv(run_dir / "panel_metrics_all_objectives.csv", index=False)
    pred_all.to_csv(run_dir / "predictions_all_objectives.csv", index=False)
    summary_df.to_csv(run_dir / "summary_all_objectives.csv", index=False)
    params = {
        "run_id": run_id,
        "aligned_predictions": str(aligned_path),
        "objectives": objectives,
        "sources": sources,
        "optimizer": {
            "name": "scipy.optimize.differential_evolution",
            "maxiter": args.maxiter,
            "popsize": args.popsize,
            "samples": args.samples,
            "seed": args.seed,
            "name": "numpy Dirichlet random/local search",
            "threshold_parameterization": "exact sweep over unique probabilities for every sampled blend",
        },
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_text = summary_df.to_string(index=False)
    notes = f"""# PDR continuous weight optimization - {run_id}

## Aim
Optimize panel-specific blend weights over the existing aligned OOF probability sources using differential evolution.

This is an OOF-level optimization step; it does not train new base models.

## Sources
{chr(10).join(f"- `{source}`" for source in sources)}

## Summary
```
{summary_text}
```
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(summary_df.to_string(index=False))
    print(panel_all.sort_values(["objective", "panel"]).to_string(index=False))


if __name__ == "__main__":
    main()
