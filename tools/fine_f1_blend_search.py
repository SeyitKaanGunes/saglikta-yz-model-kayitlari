from __future__ import annotations

import argparse
import ast
import json
import math
import re
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from train_catboost_preprocess_experiment import ROOT


CATBOOST_SINGLE_RUNS = {
    "cftr": "seyitkaangunes_27.05.2026-23.53",
    "kanser": "seyitkaangunes_27.05.2026-23.40",
    "master": "seyitkaangunes_27.05.2026-23.48",
    "pah": "seyitkaangunes_27.05.2026-23.14",
}

SOURCE_RUNS = {
    "catboost_seed_ensemble": ("catboost", "seyitkaangunes_28.05.2026-00.10"),
    "xgboost": ("xgboost", "seyitkaangunes_28.05.2026-00.35"),
    "extratrees": ("extratrees", "seyitkaangunes_28.05.2026-00.40"),
    "randomforest": ("randomforest", "seyitkaangunes_28.05.2026-00.45"),
}

SOURCES = ["catboost_single_panel", *SOURCE_RUNS]
OBJECTIVES = ["best_f1", "f1_05", "best_mcc", "balanced_accuracy_best_f1_threshold"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-grid F1-oriented probability blend search.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--step", type=float, default=0.05, help="Simplex grid step for source weights.")
    parser.add_argument("--selection-objective", default="best_f1", choices=OBJECTIVES)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def load_source(source: str) -> pd.DataFrame:
    if source == "catboost_single_panel":
        parts = []
        for dataset, run_id in CATBOOST_SINGLE_RUNS.items():
            df = pd.read_csv(ROOT / "catboost" / run_id / "cv_predictions.csv")
            parts.append(
                df[df["dataset"].eq(dataset)][["dataset", "fold", "Variant_ID", "y_true", "y_prob"]]
                .rename(columns={"y_prob": source})
            )
        return pd.concat(parts, ignore_index=True)

    family, run_id = SOURCE_RUNS[source]
    df = pd.read_csv(ROOT / family / run_id / "cv_predictions.csv")
    return df[["dataset", "fold", "Variant_ID", "y_true", "y_prob"]].rename(columns={"y_prob": source})


def aligned_predictions() -> pd.DataFrame:
    merged = load_source(SOURCES[0])
    for source in SOURCES[1:]:
        merged = merged.merge(
            load_source(source),
            on=["dataset", "fold", "Variant_ID", "y_true"],
            how="inner",
        )
    return merged


def integer_compositions(total: int, parts: int) -> list[tuple[int, ...]]:
    if parts == 1:
        return [(total,)]
    output: list[tuple[int, ...]] = []
    for value in range(total + 1):
        for rest in integer_compositions(total - value, parts - 1):
            output.append((value, *rest))
    return output


def candidate_weights(step: float) -> list[tuple[str, dict[str, float]]]:
    units = int(round(1.0 / step))
    if not math.isclose(units * step, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Step must divide 1.0 exactly enough for a simplex grid: {step}")

    candidates: list[tuple[str, dict[str, float]]] = []
    seen: set[str] = set()
    for comp in integer_compositions(units, len(SOURCES)):
        weights = {
            source: value / units
            for source, value in zip(SOURCES, comp)
            if value > 0
        }
        label = "+".join(f"{source}:{weight:.2f}" for source, weight in weights.items())
        if label not in seen:
            candidates.append((label, weights))
            seen.add(label)
    return candidates


def counts_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, int]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
    }


def metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    tn = float(counts["tn"])
    fp = float(counts["fp"])
    fn = float(counts["fn"])
    tp = float(counts["tp"])
    n = tn + fp + fn + tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    balanced_accuracy = (recall + specificity) / 2.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        "accuracy": (tp + tn) / n if n else 0.0,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
    }


def exact_best_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    order = np.argsort(-y_prob)
    sorted_prob = y_prob[order]
    sorted_true = y_true[order].astype(int)
    unique_values, group_start, group_counts = np.unique(sorted_prob, return_index=True, return_counts=True)
    # np.unique sorts ascending, but group_start refers to sorted_prob positions. Re-sort groups by descending threshold.
    group_order = np.argsort(-unique_values)
    thresholds = unique_values[group_order]
    group_end = group_start[group_order] + group_counts[group_order] - 1
    group_end = np.sort(group_end)

    cumulative_tp = np.cumsum(sorted_true)
    positives = int(sorted_true.sum())
    negatives = int(len(sorted_true) - positives)

    best_f1 = -1.0
    best_f1_threshold = 0.5
    best_f1_counts: dict[str, int] | None = None
    best_f1_idx: int | None = None
    best_mcc = -2.0
    best_mcc_threshold = 0.5
    best_mcc_counts: dict[str, int] | None = None
    best_mcc_idx: int | None = None

    for idx in group_end:
        threshold = float(sorted_prob[idx])
        tp = int(cumulative_tp[idx])
        predicted_positive = int(idx + 1)
        fp = predicted_positive - tp
        fn = positives - tp
        tn = negatives - fp
        counts = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
        metrics = metrics_from_counts(counts)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_f1_threshold = threshold
            best_f1_counts = counts
            best_f1_idx = int(idx)
        if metrics["mcc"] > best_mcc:
            best_mcc = metrics["mcc"]
            best_mcc_threshold = threshold
            best_mcc_counts = counts
            best_mcc_idx = int(idx)

    counts_05 = counts_at_threshold(y_true, y_prob, 0.5)
    metrics_05 = metrics_from_counts(counts_05)
    if metrics_05["f1"] > best_f1:
        best_f1 = metrics_05["f1"]
        best_f1_threshold = 0.5
        best_f1_counts = counts_05
        best_f1_idx = None
    if metrics_05["mcc"] > best_mcc:
        best_mcc = metrics_05["mcc"]
        best_mcc_threshold = 0.5
        best_mcc_counts = counts_05
        best_mcc_idx = None

    assert best_f1_counts is not None
    assert best_mcc_counts is not None

    def stable_threshold(idx: int | None, fallback: float) -> float:
        if idx is None or idx + 1 >= len(sorted_prob):
            return fallback
        cutoff = float(sorted_prob[idx])
        next_lower = float(sorted_prob[idx + 1])
        if cutoff <= next_lower:
            return fallback
        midpoint = (cutoff + next_lower) / 2.0
        if next_lower < midpoint <= cutoff:
            return float(midpoint)
        return float(np.nextafter(next_lower, cutoff))

    best_f1_threshold = stable_threshold(best_f1_idx, best_f1_threshold)
    best_mcc_threshold = stable_threshold(best_mcc_idx, best_mcc_threshold)

    return {
        "threshold_05": 0.5,
        "counts_05": counts_05,
        "metrics_05": metrics_05,
        "best_f1_threshold": best_f1_threshold,
        "best_f1_counts": best_f1_counts,
        "best_f1_metrics": metrics_from_counts(best_f1_counts),
        "best_mcc_threshold": best_mcc_threshold,
        "best_mcc_counts": best_mcc_counts,
        "best_mcc_metrics": metrics_from_counts(best_mcc_counts),
    }


def score_candidate(dataset: str, label: str, weights: dict[str, float], y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    best = exact_best_thresholds(y_true, y_prob)
    row: dict[str, Any] = {
        "dataset": dataset,
        "blend": label,
        "weights_json": json.dumps(weights, sort_keys=True),
        "best_f1_threshold": best["best_f1_threshold"],
        "best_mcc_threshold": best["best_mcc_threshold"],
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }
    for suffix, key in [
        ("05", "metrics_05"),
        ("best_f1_threshold", "best_f1_metrics"),
        ("best_mcc_threshold", "best_mcc_metrics"),
    ]:
        metrics = best[key]
        for metric_name, value in metrics.items():
            row[f"{metric_name}_{suffix}"] = float(value)
    for suffix, key in [
        ("05", "counts_05"),
        ("best_f1_threshold", "best_f1_counts"),
        ("best_mcc_threshold", "best_mcc_counts"),
    ]:
        counts = best[key]
        for count_name, value in counts.items():
            row[f"{count_name}_{suffix}"] = int(value)
    row["best_f1"] = row["f1_best_f1_threshold"]
    row["best_mcc"] = row["mcc_best_mcc_threshold"]
    row["f1_at_best_mcc_threshold"] = row["f1_best_mcc_threshold"]
    row["mcc_at_best_f1_threshold"] = row["mcc_best_f1_threshold"]
    row["balanced_accuracy_best_f1_threshold"] = row["balanced_accuracy_best_f1_threshold"]
    return row


def apply_weights(group: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    y_prob = np.zeros(len(group), dtype=float)
    for source, weight in weights.items():
        y_prob += group[source].to_numpy(dtype=float) * float(weight)
    return y_prob


def evaluate_candidates(predictions: pd.DataFrame, step: float) -> pd.DataFrame:
    candidates = candidate_weights(step)
    rows: list[dict[str, Any]] = []
    for dataset, group in predictions.groupby("dataset"):
        y_true = group["y_true"].to_numpy(dtype=int)
        source_probs = {source: group[source].to_numpy(dtype=float) for source in SOURCES}
        for label, weights in candidates:
            y_prob = np.zeros(len(group), dtype=float)
            for source, weight in weights.items():
                y_prob += source_probs[source] * weight
            rows.append(score_candidate(dataset, label, weights, y_true, y_prob))
    return pd.DataFrame(rows)


def select_panel_candidates(candidate_df: pd.DataFrame, objective: str) -> pd.DataFrame:
    tie_cols = ["best_f1", "mcc_at_best_f1_threshold", "f1_05", "roc_auc"]
    if objective == "f1_05":
        sort_cols = ["dataset", "f1_05", "best_f1", "mcc_05", "roc_auc"]
    elif objective == "best_mcc":
        sort_cols = ["dataset", "best_mcc", "best_f1", "f1_05", "roc_auc"]
    elif objective == "balanced_accuracy_best_f1_threshold":
        sort_cols = ["dataset", "balanced_accuracy_best_f1_threshold", *tie_cols]
    else:
        sort_cols = ["dataset", *tie_cols]
    return (
        candidate_df.sort_values(sort_cols, ascending=[True, *([False] * (len(sort_cols) - 1))])
        .groupby("dataset")
        .head(1)
        .copy()
        .reset_index(drop=True)
    )


def selected_predictions(predictions: pd.DataFrame, selected: pd.DataFrame, objective: str) -> pd.DataFrame:
    parts = []
    for _, row in selected.iterrows():
        dataset = row["dataset"]
        weights = ast.literal_eval(row["weights_json"])
        group = predictions[predictions["dataset"].eq(dataset)].copy()
        group["blend_y_prob"] = apply_weights(group, weights)
        group["blend"] = row["blend"]
        group["selection_objective"] = objective
        group["best_f1_threshold"] = row["best_f1_threshold"]
        group["best_mcc_threshold"] = row["best_mcc_threshold"]
        group["blend_y_pred_05"] = (group["blend_y_prob"] >= 0.5).astype(int)
        group["blend_y_pred_best_f1"] = (group["blend_y_prob"] >= row["best_f1_threshold"]).astype(int)
        group["blend_y_pred_best_mcc"] = (group["blend_y_prob"] >= row["best_mcc_threshold"]).astype(int)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def pooled_metrics(selected_df: pd.DataFrame, suffix: str) -> dict[str, Any]:
    counts = {
        name: int(selected_df[f"{name}_{suffix}"].sum())
        for name in ["tn", "fp", "fn", "tp"]
    }
    metrics = metrics_from_counts(counts)
    return {**{f"pooled_{key}_{suffix}": value for key, value in metrics.items()}, **{f"pooled_{key}_{suffix}": value for key, value in counts.items()}}


def summary_rows(selected_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for suffix in ["05", "best_f1_threshold", "best_mcc_threshold"]:
        row: dict[str, Any] = {"threshold_policy": suffix}
        for metric in ["accuracy", "balanced_accuracy", "mcc", "f1", "precision", "recall", "specificity"]:
            row[f"macro_{metric}"] = float(selected_df[f"{metric}_{suffix}"].mean())
        counts = {name: int(selected_df[f"{name}_{suffix}"].sum()) for name in ["tn", "fp", "fn", "tp"]}
        row.update(counts)
        row.update(metrics_from_counts(counts))
        rows.append(row)
    return pd.DataFrame(rows)


def macro_candidate_summary(candidate_df: pd.DataFrame) -> pd.DataFrame:
    return (
        candidate_df.groupby("blend", as_index=False)
        .agg(
            macro_best_f1=("best_f1", "mean"),
            macro_f1_05=("f1_05", "mean"),
            macro_best_mcc=("best_mcc", "mean"),
            macro_mcc_05=("mcc_05", "mean"),
            macro_balanced_accuracy_best_f1=("balanced_accuracy_best_f1_threshold", "mean"),
            macro_balanced_accuracy_05=("balanced_accuracy_05", "mean"),
            macro_roc_auc=("roc_auc", "mean"),
            macro_pr_auc=("pr_auc", "mean"),
        )
        .sort_values(["macro_best_f1", "macro_best_mcc", "macro_f1_05"], ascending=False)
    )


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = [[str(value) for value in row] for row in df.to_numpy().tolist()]
    widths = [max([len(col)] + [len(row[idx]) for row in rows]) for idx, col in enumerate(cols)]

    def fmt(values: list[str]) -> str:
        return "| " + " | ".join(str(values[idx]).ljust(widths[idx]) for idx in range(len(cols))) + " |"

    return "\n".join([fmt(cols), "| " + " | ".join("-" * width for width in widths) + " |"] + [fmt(row) for row in rows])


def format_float(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = out[col].map(lambda value: f"{float(value):.4f}")
    return out


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")
    run_dir.mkdir(parents=True)

    predictions = aligned_predictions()
    candidate_df = evaluate_candidates(predictions, args.step)
    selected = select_panel_candidates(candidate_df, args.selection_objective)
    selected_preds = selected_predictions(predictions, selected, args.selection_objective)
    macro_df = macro_candidate_summary(candidate_df)
    selected_summary = summary_rows(selected)

    candidate_df.to_csv(run_dir / "all_fine_blend_candidates.csv", index=False)
    macro_df.to_csv(run_dir / "macro_fine_blend_summary.csv", index=False)
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False)
    selected_preds.to_csv(run_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False)

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "fine_grid_f1_probability_blend_search",
        "selection_objective": args.selection_objective,
        "simplex_step": args.step,
        "sources": {
            "catboost_single_panel": CATBOOST_SINGLE_RUNS,
            **{source: {"family": family, "run_id": source_run_id} for source, (family, source_run_id) in SOURCE_RUNS.items()},
        },
        "candidate_count_per_panel": len(candidate_weights(args.step)),
        "threshold_policy": "Exact threshold scan over unique OOF probabilities plus threshold 0.5.",
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    panel_cols = [
        "dataset",
        "blend",
        "best_f1_threshold",
        "best_f1",
        "f1_05",
        "best_mcc",
        "mcc_05",
        "balanced_accuracy_best_f1_threshold",
        "balanced_accuracy_05",
        "fp_best_f1_threshold",
        "fn_best_f1_threshold",
    ]
    panel_float_cols = [
        "best_f1_threshold",
        "best_f1",
        "f1_05",
        "best_mcc",
        "mcc_05",
        "balanced_accuracy_best_f1_threshold",
        "balanced_accuracy_05",
    ]
    summary_float_cols = [
        "macro_accuracy",
        "macro_balanced_accuracy",
        "macro_mcc",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
        "accuracy",
        "balanced_accuracy",
        "mcc",
        "f1",
        "precision",
        "recall",
        "specificity",
    ]
    macro_cols = [
        "blend",
        "macro_best_f1",
        "macro_f1_05",
        "macro_best_mcc",
        "macro_mcc_05",
        "macro_balanced_accuracy_best_f1",
        "macro_balanced_accuracy_05",
        "macro_roc_auc",
        "macro_pr_auc",
    ]
    macro_float_cols = [col for col in macro_cols if col != "blend"]

    notes = f"""# Fine F1 blend search - {run_id}

## Amaç
Resmi metrik F1 olduğu için mevcut beş OOF kaynak modelinin olasılıklarını daha geniş bir ağırlık gridinde taramak.

Bu koşu yeni model eğitmez. Önceki OOF tahminleri üzerinde `{args.step:.2f}` adımlı tam simplex ağırlık araması ve exact threshold taraması yapar.

Seçim objective: `{args.selection_objective}`.

## Panel Bazlı Seçilen Blendler
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Blend Özetleri
{markdown_table(format_float(selected_summary, summary_float_cols))}

## En İyi Global Blendler
{markdown_table(format_float(macro_df.head(12)[macro_cols], macro_float_cols))}

## Dosyalar
- `all_fine_blend_candidates.csv`: tüm panel/ağırlık adayları.
- `macro_fine_blend_summary.csv`: aynı ağırlığı tüm panellerde kullanma makro sıralaması.
- `selected_panel_blends.csv`: panel bazlı seçilen fine-grid blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve label kolonları.
- `selected_summary.csv`: seçilen blendin macro ve pooled metrikleri.
- `model_params.json`: kaynak runlar, grid ve seçim politikası.

## Not
Threshold ve ağırlıklar OOF üzerinde seçildiği için hidden testte iyimserlik riski vardır. Yine de bu arama, F1'i resmi hedef kabul ettiğimiz durumda hangi yönde ilerlemenin mantıklı olduğunu gösterir.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[panel_cols].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
