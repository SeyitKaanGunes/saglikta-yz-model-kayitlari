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
    balanced_accuracy_score,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

from train_catboost_preprocess_experiment import ROOT


SOURCE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-10.22"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate negative-aware threshold strategies on blend OOF predictions.")
    parser.add_argument("--source-run", default=str(SOURCE_RUN), help="Run folder with selected_blend_predictions.csv.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def threshold_grid(y_prob: np.ndarray) -> np.ndarray:
    unique = np.unique(y_prob)
    midpoints = (unique[:-1] + unique[1:]) / 2.0 if len(unique) > 1 else np.array([])
    quantiles = np.quantile(y_prob, np.linspace(0.01, 0.99, 199))
    fixed = np.array([0.0, 0.5, 1.0])
    return np.unique(np.clip(np.concatenate([fixed, unique, midpoints, quantiles]), 0.0, 1.0))


def specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return float(tn / (tn + fp)) if (tn + fp) else 0.0


def metric_row(dataset: str, threshold: float, y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return {
        "dataset": dataset,
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "actual_0": int((y_true == 0).sum()),
        "actual_1": int((y_true == 1).sum()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f0_5": float(fbeta_score(y_true, y_pred, beta=0.5, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity(y_true, y_pred),
        "fpr": float(fp / (tn + fp)) if (tn + fp) else 0.0,
        "fnr": float(fn / (tp + fn)) if (tp + fn) else 0.0,
    }


def evaluate_thresholds(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset, group in predictions.groupby("dataset"):
        y_true = group["y_true"].to_numpy(dtype=int)
        y_prob = group["blend_y_prob"].to_numpy(dtype=float)
        for threshold in threshold_grid(y_prob):
            rows.append(metric_row(dataset, float(threshold), y_true, y_prob))
    return pd.DataFrame(rows)


def best_row(df: pd.DataFrame, sort_cols: list[str], ascending: list[bool]) -> pd.Series:
    return df.sort_values(sort_cols, ascending=ascending).iloc[0]


def constrained_best(
    df: pd.DataFrame,
    filter_expr: pd.Series,
    sort_cols: list[str],
    ascending: list[bool],
) -> pd.Series:
    filtered = df[filter_expr].copy()
    if filtered.empty:
        filtered = df.copy()
    return best_row(filtered, sort_cols, ascending)


def select_strategies(threshold_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for dataset, panel in threshold_df.groupby("dataset"):
        baseline = panel[np.isclose(panel["threshold"], 0.5)].iloc[0]
        baseline_fp = int(baseline["fp"])
        strategy_rows: list[tuple[str, pd.Series]] = [
            ("threshold_0.50", baseline),
            ("best_mcc", best_row(panel, ["mcc", "f1", "specificity"], [False, False, False])),
            (
                "best_balanced_accuracy",
                best_row(panel, ["balanced_accuracy", "mcc", "f1"], [False, False, False]),
            ),
            ("best_f0_5", best_row(panel, ["f0_5", "mcc", "specificity"], [False, False, False])),
            (
                "max_specificity_recall_ge_0.95",
                constrained_best(
                    panel,
                    panel["recall"] >= 0.95,
                    ["specificity", "mcc", "f1"],
                    [False, False, False],
                ),
            ),
            (
                "max_specificity_recall_ge_0.90",
                constrained_best(
                    panel,
                    panel["recall"] >= 0.90,
                    ["specificity", "mcc", "f1"],
                    [False, False, False],
                ),
            ),
        ]

        for target in [0.60, 0.65, 0.70, 0.75, 0.80]:
            strategy_rows.append(
                (
                    f"max_mcc_specificity_ge_{target:.2f}",
                    constrained_best(
                        panel,
                        panel["specificity"] >= target,
                        ["mcc", "f1", "specificity"],
                        [False, False, False],
                    ),
                )
            )

        for reduction in [0.10, 0.20, 0.30, 0.40]:
            max_fp = math.floor(baseline_fp * (1.0 - reduction))
            strategy_rows.append(
                (
                    f"max_mcc_fp_reduction_ge_{int(reduction * 100)}pct",
                    constrained_best(
                        panel,
                        panel["fp"] <= max_fp,
                        ["mcc", "f1", "specificity"],
                        [False, False, False],
                    ),
                )
            )

        for strategy, row in strategy_rows:
            item = row.copy()
            item["strategy"] = strategy
            item["baseline_fp"] = baseline_fp
            item["fp_delta_vs_05"] = int(row["fp"]) - baseline_fp
            item["fp_reduction_vs_05"] = (baseline_fp - int(row["fp"])) / baseline_fp if baseline_fp else 0.0
            rows.append(item)

    return pd.DataFrame(rows)


def metrics_from_counts(counts: pd.Series) -> dict[str, float]:
    tn = float(counts["tn"])
    fp = float(counts["fp"])
    fn = float(counts["fn"])
    tp = float(counts["tp"])
    n = tn + fp + fn + tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        "pooled_accuracy": (tp + tn) / n if n else 0.0,
        "pooled_balanced_accuracy": (recall + spec) / 2.0,
        "pooled_mcc": mcc,
        "pooled_f1": f1,
        "pooled_precision": precision,
        "pooled_recall": recall,
        "pooled_specificity": spec,
    }


def strategy_summary(selected_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    baseline = selected_df[selected_df["strategy"].eq("threshold_0.50")]
    baseline_counts = baseline[["tn", "fp", "fn", "tp"]].sum()
    baseline_pooled = metrics_from_counts(baseline_counts)
    baseline_macro = baseline[["accuracy", "balanced_accuracy", "mcc", "f1", "precision", "recall", "specificity"]].mean()

    for strategy, group in selected_df.groupby("strategy"):
        counts = group[["tn", "fp", "fn", "tp"]].sum()
        pooled = metrics_from_counts(counts)
        macro = group[["accuracy", "balanced_accuracy", "mcc", "f1", "precision", "recall", "specificity"]].mean()
        row: dict[str, Any] = {
            "strategy": strategy,
            "macro_accuracy": float(macro["accuracy"]),
            "macro_balanced_accuracy": float(macro["balanced_accuracy"]),
            "macro_mcc": float(macro["mcc"]),
            "macro_f1": float(macro["f1"]),
            "macro_precision": float(macro["precision"]),
            "macro_recall": float(macro["recall"]),
            "macro_specificity": float(macro["specificity"]),
            "tn": int(counts["tn"]),
            "fp": int(counts["fp"]),
            "fn": int(counts["fn"]),
            "tp": int(counts["tp"]),
            "fp_delta_vs_05": int(counts["fp"] - baseline_counts["fp"]),
            "fn_delta_vs_05": int(counts["fn"] - baseline_counts["fn"]),
        }
        row.update(pooled)
        row["macro_mcc_delta_vs_05"] = row["macro_mcc"] - float(baseline_macro["mcc"])
        row["macro_f1_delta_vs_05"] = row["macro_f1"] - float(baseline_macro["f1"])
        row["macro_balanced_accuracy_delta_vs_05"] = row["macro_balanced_accuracy"] - float(
            baseline_macro["balanced_accuracy"]
        )
        row["pooled_mcc_delta_vs_05"] = row["pooled_mcc"] - baseline_pooled["pooled_mcc"]
        row["pooled_f1_delta_vs_05"] = row["pooled_f1"] - baseline_pooled["pooled_f1"]
        row["pooled_balanced_accuracy_delta_vs_05"] = (
            row["pooled_balanced_accuracy"] - baseline_pooled["pooled_balanced_accuracy"]
        )
        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        ["macro_balanced_accuracy", "macro_mcc", "macro_f1"],
        ascending=False,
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
    source_run = Path(args.source_run).resolve()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")
    run_dir.mkdir(parents=True)

    predictions = pd.read_csv(source_run / "selected_blend_predictions.csv")
    threshold_df = evaluate_thresholds(predictions)
    selected_df = select_strategies(threshold_df)
    summary_df = strategy_summary(selected_df)

    threshold_df.to_csv(run_dir / "all_threshold_candidates.csv", index=False)
    selected_df.to_csv(run_dir / "strategy_panel_metrics.csv", index=False)
    summary_df.to_csv(run_dir / "strategy_macro_summary.csv", index=False)

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "negative_aware_threshold_search",
        "source_run": str(source_run.relative_to(ROOT)),
        "probability_column": "blend_y_prob",
        "strategies": sorted(selected_df["strategy"].unique().tolist()),
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_cols = [
        "strategy",
        "macro_balanced_accuracy",
        "macro_mcc",
        "macro_f1",
        "macro_specificity",
        "macro_recall",
        "macro_precision",
        "fp",
        "fn",
        "fp_delta_vs_05",
        "fn_delta_vs_05",
    ]
    float_cols = [
        "macro_balanced_accuracy",
        "macro_mcc",
        "macro_f1",
        "macro_specificity",
        "macro_recall",
        "macro_precision",
    ]
    top_summary = summary_df[summary_cols].head(15)
    baseline_row = summary_df[summary_df["strategy"].eq("threshold_0.50")][summary_cols]

    selected_view_cols = [
        "dataset",
        "strategy",
        "threshold",
        "tn",
        "fp",
        "fn",
        "tp",
        "balanced_accuracy",
        "mcc",
        "f1",
        "specificity",
        "recall",
    ]
    panel_view = selected_df[selected_df["strategy"].isin(
        [
            "threshold_0.50",
            "best_balanced_accuracy",
            "max_mcc_specificity_ge_0.65",
            "max_mcc_specificity_ge_0.70",
            "max_specificity_recall_ge_0.90",
        ]
    )][selected_view_cols].sort_values(["strategy", "dataset"])
    panel_float_cols = ["threshold", "balanced_accuracy", "mcc", "f1", "specificity", "recall"]

    notes = f"""# Negative-aware threshold search - {run_id}

## Amaç
Kaynak OOF blend: `{source_run.relative_to(ROOT)}`.

Bu koşu model eğitmez; mevcut blend olasılıkları üzerinde panel bazlı threshold stratejilerini dener. Hedef negatif sınıfı daha iyi yakalamak, yani FP sayısını ve FPR'ı düşürmektir.

## Baseline
{markdown_table(format_float(baseline_row, float_cols))}

## En İyi Stratejiler
{markdown_table(format_float(top_summary, float_cols))}

## Seçilmiş Panel Detayı
{markdown_table(format_float(panel_view, panel_float_cols))}

## Dosyalar
- `all_threshold_candidates.csv`: panel bazlı tüm threshold adayları.
- `strategy_panel_metrics.csv`: her stratejinin panel bazlı seçtiği threshold ve metrikler.
- `strategy_macro_summary.csv`: strateji bazlı macro/pooled özet ve baseline farkları.
- `model_params.json`: kaynak run ve strateji bilgisi.

## Not
Bu değerler hidden test değil, OOF/CV tahminleri üzerinde threshold aramasıdır. Threshold'u OOF üzerinde seçmek validasyon performansını iyimser gösterebilir; final karar için özellikle küçük panellerde daha konservatif seçim tercih edilmeli.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(summary_df[summary_cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
