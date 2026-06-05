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
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_RUN = ROOT / "ensemble" / "alperen_03.06.2026-20.40"
SOURCE_THRESHOLD_COLUMNS = ["selected_threshold", "prior_aware_threshold", "best_mcc_threshold", "best_f1_threshold"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select panel-local thresholds with positive-class F1 as the primary "
            "metric and MCC/specificity as guardrails under a target positive prior."
        )
    )
    parser.add_argument("--source-run", default=str(DEFAULT_SOURCE_RUN))
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--primary-prior", type=float, default=0.80)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument(
        "--max-expected-f1-drop",
        type=float,
        default=0.005,
        help="Allowed drop from best expected F1 at the primary prior before MCC guardrail selection.",
    )
    parser.add_argument(
        "--max-observed-f1-drop",
        type=float,
        default=0.005,
        help="Allowed drop from best observed OOF F1 before MCC guardrail selection.",
    )
    parser.add_argument(
        "--max-recall-drop",
        type=float,
        default=0.030,
        help="Allowed observed recall drop from the best expected-F1 threshold.",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.90,
        help="Hard lower bound for observed positive-class recall in guarded threshold selection.",
    )
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def prior_col(prefix: str, prior: float) -> str:
    return f"{prefix}_prior_{int(round(prior * 100)):02d}"


def threshold_grid(y_prob: np.ndarray, extra_thresholds: list[float] | None = None) -> np.ndarray:
    unique = np.unique(np.clip(y_prob, 0.0, 1.0))
    midpoints = (unique[:-1] + unique[1:]) / 2.0 if len(unique) > 1 else np.array([], dtype=float)
    quantiles = np.quantile(y_prob, np.linspace(0.005, 0.995, 199))
    fixed = np.array([0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0])
    extra = np.array(extra_thresholds or [], dtype=float)
    return np.unique(np.clip(np.concatenate([fixed, unique, midpoints, quantiles, extra]), 0.0, 1.0))


def normalize_source_threshold(predictions: pd.DataFrame, predictions_path: Path) -> tuple[pd.DataFrame, str]:
    for col in SOURCE_THRESHOLD_COLUMNS:
        if col in predictions.columns:
            out = predictions.copy()
            out["selected_threshold"] = out[col].astype(float)
            return out, col
    raise ValueError(
        f"Missing usable source threshold column in {predictions_path}: "
        f"expected one of {SOURCE_THRESHOLD_COLUMNS}"
    )


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    return {
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
    }


def specificity_from_counts(tn: float, fp: float) -> float:
    return float(tn / (tn + fp)) if (tn + fp) else 0.0


def metrics_from_counts(tn: float, fp: float, fn: float, tp: float) -> dict[str, float]:
    n = tn + fp + fn + tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        "accuracy": float((tp + tn) / n) if n else 0.0,
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "mcc": float(mcc),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
    }


def expected_metrics(recall: float, specificity: float, positive_prior: float) -> dict[str, float]:
    p = positive_prior
    n = 1.0 - p
    tp = p * recall
    fn = p * (1.0 - recall)
    tn = n * specificity
    fp = n * (1.0 - specificity)
    metrics = metrics_from_counts(tn=tn, fp=fp, fn=fn, tp=tp)
    metrics["predicted_positive_rate"] = float(tp + fp)
    metrics["all_positive_f1"] = float(2.0 * p / (1.0 + p))
    metrics["f1_margin_vs_all_positive"] = float(metrics["f1"] - metrics["all_positive_f1"])
    metrics["fp_per_1000"] = float(fp * 1000.0)
    metrics["fn_per_1000"] = float(fn * 1000.0)
    return metrics


def metric_row(
    dataset: str,
    threshold: float,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    priors: list[float],
    roc_auc_value: float | None = None,
    pr_auc_value: float | None = None,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    counts = confusion_counts(y_true, y_pred)
    metrics = metrics_from_counts(
        tn=float(counts["tn"]),
        fp=float(counts["fp"]),
        fn=float(counts["fn"]),
        tp=float(counts["tp"]),
    )
    row: dict[str, Any] = {
        "dataset": dataset,
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "actual_0": int((y_true == 0).sum()),
        "actual_1": int((y_true == 1).sum()),
        **counts,
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "mcc": metrics["mcc"],
        "f1": metrics["f1"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "specificity": metrics["specificity"],
    }
    row["roc_auc"] = float(roc_auc_value) if roc_auc_value is not None else float("nan")
    row["pr_auc"] = float(pr_auc_value) if pr_auc_value is not None else float("nan")

    for prior in priors:
        expected = expected_metrics(row["recall"], row["specificity"], prior)
        for key, value in expected.items():
            row[prior_col(key, prior)] = value
    return row


def evaluate_thresholds(predictions: pd.DataFrame, priors: list[float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset, group in predictions.groupby("dataset"):
        y_true = group["y_true"].to_numpy(dtype=int)
        y_prob = group["blend_y_prob"].to_numpy(dtype=float)
        try:
            roc_auc_value = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            roc_auc_value = float("nan")
        try:
            pr_auc_value = float(average_precision_score(y_true, y_prob))
        except ValueError:
            pr_auc_value = float("nan")
        source_thresholds = group["selected_threshold"].dropna().astype(float).unique().tolist()
        for threshold in threshold_grid(y_prob, extra_thresholds=source_thresholds):
            rows.append(
                metric_row(
                    dataset,
                    float(threshold),
                    y_true,
                    y_prob,
                    priors,
                    roc_auc_value=roc_auc_value,
                    pr_auc_value=pr_auc_value,
                )
            )
    return pd.DataFrame(rows)


def best_row(df: pd.DataFrame, sort_cols: list[str], ascending: list[bool]) -> pd.Series:
    return df.sort_values(sort_cols, ascending=ascending).iloc[0]


def select_panel_thresholds(
    threshold_df: pd.DataFrame,
    predictions: pd.DataFrame,
    primary_prior: float,
    max_expected_f1_drop: float,
    max_observed_f1_drop: float,
    max_recall_drop: float,
    min_recall: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    exp_f1_col = prior_col("f1", primary_prior)
    exp_mcc_col = prior_col("mcc", primary_prior)
    exp_precision_col = prior_col("precision", primary_prior)
    exp_pred_pos_col = prior_col("predicted_positive_rate", primary_prior)
    exp_margin_col = prior_col("f1_margin_vs_all_positive", primary_prior)

    for dataset, panel in threshold_df.groupby("dataset"):
        observed_best = best_row(panel, ["f1", "mcc", "specificity", "precision"], [False, False, False, False])
        expected_best = best_row(panel, [exp_f1_col, exp_mcc_col, "f1", "specificity"], [False, False, False, False])
        mcc_best = best_row(panel, ["mcc", "f1", "specificity"], [False, False, False])

        selected_threshold = float(predictions.loc[predictions["dataset"].eq(dataset), "selected_threshold"].mode().iloc[0])
        current_candidates = panel[np.isclose(panel["threshold"], selected_threshold)]
        current = current_candidates.iloc[0] if not current_candidates.empty else best_row(
            panel.assign(threshold_delta=(panel["threshold"] - selected_threshold).abs()),
            ["threshold_delta"],
            [True],
        )

        recall_floor = max(min_recall, float(observed_best["recall"]) - max_recall_drop)
        guarded = panel[
            (panel[exp_f1_col] >= float(expected_best[exp_f1_col]) - max_expected_f1_drop)
            & (panel["f1"] >= float(observed_best["f1"]) - max_observed_f1_drop)
            & (panel["recall"] >= recall_floor)
        ].copy()
        if guarded.empty:
            guarded = panel[
                (panel[exp_f1_col] >= float(expected_best[exp_f1_col]) - max_expected_f1_drop)
                & (panel["f1"] >= float(observed_best["f1"]) - max_observed_f1_drop)
            ].copy()
        if guarded.empty:
            guarded = panel.copy()

        guarded_selected = best_row(
            guarded,
            [exp_mcc_col, "mcc", "specificity", exp_f1_col, exp_precision_col, "recall"],
            [False, False, False, False, False, False],
        )

        for strategy, row in [
            ("source_selected", current),
            ("best_observed_f1", observed_best),
            ("best_expected_f1_primary_prior", expected_best),
            ("best_observed_mcc", mcc_best),
            ("f1_preserving_prior_mcc_guarded", guarded_selected),
        ]:
            item = row.to_dict()
            item["strategy"] = strategy
            item["primary_prior"] = primary_prior
            item["expected_f1_gap_vs_best"] = float(row[exp_f1_col] - expected_best[exp_f1_col])
            item["observed_f1_gap_vs_best"] = float(row["f1"] - observed_best["f1"])
            item["recall_gap_vs_best_observed_f1"] = float(row["recall"] - observed_best["recall"])
            item["selected_by_guard"] = strategy == "f1_preserving_prior_mcc_guarded"
            item["expected_f1_primary"] = float(row[exp_f1_col])
            item["expected_mcc_primary"] = float(row[exp_mcc_col])
            item["expected_precision_primary"] = float(row[exp_precision_col])
            item["expected_predicted_positive_rate_primary"] = float(row[exp_pred_pos_col])
            item["expected_f1_margin_vs_all_positive_primary"] = float(row[exp_margin_col])
            rows.append(item)

    return pd.DataFrame(rows)


def selected_predictions(predictions: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    thresholds = (
        selected[selected["strategy"].eq("f1_preserving_prior_mcc_guarded")]
        .set_index("dataset")["threshold"]
        .to_dict()
    )
    out = predictions.copy()
    out["prior_aware_threshold"] = out["dataset"].map(thresholds).astype(float)
    out["prior_aware_y_pred"] = (out["blend_y_prob"] >= out["prior_aware_threshold"]).astype(int)
    out["threshold_policy"] = "f1_preserving_prior_mcc_guarded"
    return out


def summarize_selected(predictions: pd.DataFrame, priors: list[float]) -> pd.DataFrame:
    panel_rows: list[dict[str, Any]] = []
    for dataset, group in predictions.groupby("dataset"):
        y_true = group["y_true"].to_numpy(dtype=int)
        y_pred = group["prior_aware_y_pred"].to_numpy(dtype=int)
        y_prob = group["blend_y_prob"].to_numpy(dtype=float)
        counts = confusion_counts(y_true, y_pred)
        metrics = metrics_from_counts(**{k: float(v) for k, v in counts.items()})
        row: dict[str, Any] = {
            "scope": dataset,
            "threshold": float(group["prior_aware_threshold"].iloc[0]),
            "n": int(len(group)),
            "actual_0": int((y_true == 0).sum()),
            "actual_1": int((y_true == 1).sum()),
            **counts,
            **metrics,
        }
        row["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
        row["pr_auc"] = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
        for prior in priors:
            expected = expected_metrics(metrics["recall"], metrics["specificity"], prior)
            for key, value in expected.items():
                row[prior_col(key, prior)] = value
        panel_rows.append(row)

    panel_df = pd.DataFrame(panel_rows).sort_values("scope")
    expected_metric_keys = [
        "accuracy",
        "balanced_accuracy",
        "mcc",
        "f1",
        "precision",
        "recall",
        "specificity",
        "predicted_positive_rate",
        "all_positive_f1",
        "f1_margin_vs_all_positive",
        "fp_per_1000",
        "fn_per_1000",
    ]
    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "mcc",
        "f1",
        "precision",
        "recall",
        "specificity",
        "roc_auc",
        "pr_auc",
        *[prior_col(key, prior) for prior in priors for key in expected_metric_keys],
    ]
    macro_row: dict[str, Any] = {"scope": "macro_equal_panel", "threshold": float("nan")}
    for count_col in ["n", "actual_0", "actual_1", "tn", "fp", "fn", "tp"]:
        macro_row[count_col] = int(panel_df[count_col].sum())
    for col in metric_cols:
        macro_row[col] = float(panel_df[col].mean())

    counts = panel_df[["tn", "fp", "fn", "tp"]].sum()
    pooled_metrics = metrics_from_counts(
        tn=float(counts["tn"]),
        fp=float(counts["fp"]),
        fn=float(counts["fn"]),
        tp=float(counts["tp"]),
    )
    pooled_row: dict[str, Any] = {
        "scope": "pooled_all_rows",
        "threshold": float("nan"),
        "n": int(panel_df["n"].sum()),
        "actual_0": int(panel_df["actual_0"].sum()),
        "actual_1": int(panel_df["actual_1"].sum()),
        "tn": int(counts["tn"]),
        "fp": int(counts["fp"]),
        "fn": int(counts["fn"]),
        "tp": int(counts["tp"]),
        **pooled_metrics,
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
    }
    for prior in priors:
        expected = expected_metrics(pooled_metrics["recall"], pooled_metrics["specificity"], prior)
        for key, value in expected.items():
            pooled_row[prior_col(key, prior)] = value

    return pd.concat([pd.DataFrame([macro_row, pooled_row]), panel_df], ignore_index=True)


def source_selected_summary(predictions: pd.DataFrame, priors: list[float]) -> pd.DataFrame:
    out = predictions.copy()
    out["prior_aware_threshold"] = out["selected_threshold"].astype(float)
    out["prior_aware_y_pred"] = (out["blend_y_prob"] >= out["prior_aware_threshold"]).astype(int)
    return summarize_selected(out, priors)


def comparison_to_source(source_summary: pd.DataFrame, selected_summary: pd.DataFrame) -> pd.DataFrame:
    merge_cols = ["scope"]
    compare_cols = [
        "f1",
        "mcc",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "tn",
        "fp",
        "fn",
        "tp",
        "f1_prior_80",
        "mcc_prior_80",
        "precision_prior_80",
        "predicted_positive_rate_prior_80",
        "f1_margin_vs_all_positive_prior_80",
    ]
    source = source_summary[merge_cols + compare_cols].copy()
    selected = selected_summary[merge_cols + compare_cols].copy()
    merged = source.merge(selected, on="scope", suffixes=("_source", "_prior_aware"))
    for col in compare_cols:
        merged[f"{col}_delta"] = merged[f"{col}_prior_aware"] - merged[f"{col}_source"]
    return merged


def write_markdown(
    output_dir: Path,
    source_run: Path,
    selected_summary: pd.DataFrame,
    comparison: pd.DataFrame,
    selected_panel_rows: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    macro = selected_summary[selected_summary["scope"].eq("macro_equal_panel")].iloc[0]
    pooled = selected_summary[selected_summary["scope"].eq("pooled_all_rows")].iloc[0]
    macro_delta = comparison[comparison["scope"].eq("macro_equal_panel")].iloc[0]
    pooled_delta = comparison[comparison["scope"].eq("pooled_all_rows")].iloc[0]
    panel_selected = selected_panel_rows[selected_panel_rows["strategy"].eq("f1_preserving_prior_mcc_guarded")].copy()

    def fmt(value: Any, digits: int = 6) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.{digits}f}"
        return str(value)

    lines = [
        f"# Prior-aware threshold selection - {output_dir.name}",
        "",
        "## Amaç",
        "",
        "Bu koşu, mevcut blend olasılıklarını değiştirmeden panel bazlı karar eşiklerini yeniden seçer. Birincil hedef pozitif sınıf F1'dir. MCC, specificity, precision ve FP/FN dengesi F1'i bozmayan adaylar arasında karar verdiren guardrail metrikleridir.",
        "",
        "## Protokol",
        "",
        f"- Kaynak run: `{source_run.relative_to(ROOT)}`",
        f"- Primary prior: `{args.primary_prior:.2f}` pozitif sınıf",
        f"- F1 toleransı: expected `{args.max_expected_f1_drop:.3f}`, observed `{args.max_observed_f1_drop:.3f}`",
        f"- Recall guardrail: minimum `{args.min_recall:.2f}`, best observed-F1 threshold'una göre maksimum düşüş `{args.max_recall_drop:.3f}`",
        "- Seçim mantığı: F1 tolerans bandında kalan eşikler içinde MCC, specificity ve precision yüksek olan eşik seçildi.",
        "",
        "## Özet Sonuç",
        "",
        "| Scope | F1 | MCC | Balanced Acc | Precision | Recall | Specificity | F1@80% | MCC@80% | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Macro | {fmt(macro['f1'])} | {fmt(macro['mcc'])} | {fmt(macro['balanced_accuracy'])} | "
            f"{fmt(macro['precision'])} | {fmt(macro['recall'])} | {fmt(macro['specificity'])} | "
            f"{fmt(macro['f1_prior_80'])} | {fmt(macro['mcc_prior_80'])} | {fmt(macro['fp'], 0)} | {fmt(macro['fn'], 0)} |"
        ),
        (
            f"| Pooled | {fmt(pooled['f1'])} | {fmt(pooled['mcc'])} | {fmt(pooled['balanced_accuracy'])} | "
            f"{fmt(pooled['precision'])} | {fmt(pooled['recall'])} | {fmt(pooled['specificity'])} | "
            f"{fmt(pooled['f1_prior_80'])} | {fmt(pooled['mcc_prior_80'])} | {fmt(pooled['fp'], 0)} | {fmt(pooled['fn'], 0)} |"
        ),
        "",
        "## Kaynak Run'a Göre Değişim",
        "",
        "| Scope | F1 delta | MCC delta | Specificity delta | F1@80% delta | MCC@80% delta | FP delta | FN delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Macro | {fmt(macro_delta['f1_delta'])} | {fmt(macro_delta['mcc_delta'])} | "
            f"{fmt(macro_delta['specificity_delta'])} | {fmt(macro_delta['f1_prior_80_delta'])} | "
            f"{fmt(macro_delta['mcc_prior_80_delta'])} | {fmt(macro_delta['fp_delta'], 0)} | {fmt(macro_delta['fn_delta'], 0)} |"
        ),
        (
            f"| Pooled | {fmt(pooled_delta['f1_delta'])} | {fmt(pooled_delta['mcc_delta'])} | "
            f"{fmt(pooled_delta['specificity_delta'])} | {fmt(pooled_delta['f1_prior_80_delta'])} | "
            f"{fmt(pooled_delta['mcc_prior_80_delta'])} | {fmt(pooled_delta['fp_delta'], 0)} | {fmt(pooled_delta['fn_delta'], 0)} |"
        ),
        "",
        "## Panel Eşikleri",
        "",
        "| Panel | Threshold | F1 | MCC | Precision | Recall | Specificity | F1@80% | MCC@80% | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in panel_selected.sort_values("dataset").iterrows():
        lines.append(
            f"| {row['dataset']} | {fmt(row['threshold'])} | {fmt(row['f1'])} | {fmt(row['mcc'])} | "
            f"{fmt(row['precision'])} | {fmt(row['recall'])} | {fmt(row['specificity'])} | "
            f"{fmt(row['f1_prior_80'])} | {fmt(row['mcc_prior_80'])} | {fmt(row['fp'], 0)} | {fmt(row['fn'], 0)} |"
        )
    lines.extend(
        [
            "",
            "## Karar",
            "",
            "Bu run yeni model eğitimi değildir; mevcut olasılıkların final dağılımına daha yakın bir eşik seçimiyle değerlendirilmesidir. Final skor patojenik F1 ise F1 kaybı yaratmayan eşikler korunur. MCC ve specificity yalnız F1 toleransı içinde karar verdirir.",
            "",
        ]
    )
    (output_dir / "experiment_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_run = Path(args.source_run).resolve()
    predictions_path = source_run / "selected_blend_predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {predictions_path}")

    priors = [float(item.strip()) for item in args.priors.split(",") if item.strip()]
    if args.primary_prior not in priors:
        priors.append(args.primary_prior)
        priors = sorted(set(priors))
    for prior in priors:
        if not 0.0 < prior < 1.0:
            raise ValueError(f"Prior must be between 0 and 1: {prior}")

    predictions_raw = pd.read_csv(predictions_path)
    required = {"dataset", "y_true", "blend_y_prob"}
    missing = required.difference(predictions_raw.columns)
    if missing:
        raise ValueError(f"Missing required columns in {predictions_path}: {sorted(missing)}")
    predictions, source_threshold_column = normalize_source_threshold(predictions_raw, predictions_path)
    required = {"dataset", "y_true", "blend_y_prob", "selected_threshold"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing required columns in {predictions_path}: {sorted(missing)}")

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    output_dir = ROOT / "ensemble" / f"{safe_slug(args.github_login)}_{timestamp}"
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    threshold_candidates = evaluate_thresholds(predictions, priors)
    selected_panel_rows = select_panel_thresholds(
        threshold_df=threshold_candidates,
        predictions=predictions,
        primary_prior=args.primary_prior,
        max_expected_f1_drop=args.max_expected_f1_drop,
        max_observed_f1_drop=args.max_observed_f1_drop,
        max_recall_drop=args.max_recall_drop,
        min_recall=args.min_recall,
    )
    selected_preds = selected_predictions(predictions, selected_panel_rows)
    selected_summary = summarize_selected(selected_preds, priors)
    source_summary = source_selected_summary(predictions, priors)
    comparison = comparison_to_source(source_summary, selected_summary)

    threshold_candidates.to_csv(output_dir / "all_threshold_candidates.csv", index=False)
    selected_panel_rows.to_csv(output_dir / "selected_panel_thresholds.csv", index=False)
    selected_preds.to_csv(output_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(output_dir / "selected_summary.csv", index=False)
    selected_summary.to_csv(output_dir / "results_summary.csv", index=False)
    source_summary.to_csv(output_dir / "source_selected_summary.csv", index=False)
    comparison.to_csv(output_dir / "comparison_to_source.csv", index=False)

    params = {
        "run_type": "prior_aware_threshold_selection",
        "source_run": str(source_run.relative_to(ROOT)),
        "source_predictions": str(predictions_path.relative_to(ROOT)),
        "source_threshold_column": source_threshold_column,
        "primary_metric": "positive_class_f1",
        "primary_prior": args.primary_prior,
        "scenario_priors": priors,
        "guardrail_metrics": ["mcc", "specificity", "precision", "recall", "fp", "fn"],
        "selection_rule": {
            "max_expected_f1_drop": args.max_expected_f1_drop,
            "max_observed_f1_drop": args.max_observed_f1_drop,
            "max_recall_drop": args.max_recall_drop,
            "min_recall": args.min_recall,
            "sort_after_f1_filter": [
                prior_col("mcc", args.primary_prior),
                "mcc",
                "specificity",
                prior_col("f1", args.primary_prior),
                prior_col("precision", args.primary_prior),
                "recall",
            ],
        },
        "selected_thresholds": (
            selected_panel_rows[selected_panel_rows["strategy"].eq("f1_preserving_prior_mcc_guarded")]
            .set_index("dataset")["threshold"]
            .astype(float)
            .to_dict()
        ),
    }
    (output_dir / "model_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    write_markdown(output_dir, source_run, selected_summary, comparison, selected_panel_rows, args)

    print(f"Wrote prior-aware threshold run: {output_dir}")
    print(selected_summary[selected_summary["scope"].isin(["macro_equal_panel", "pooled_all_rows"])].to_string(index=False))


if __name__ == "__main__":
    main()
