from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fine_f1_blend_search import exact_best_thresholds, metrics_from_counts
from train_catboost_preprocess_experiment import ROOT, load_frames


RUN_A_ID = "seyitkaangunes_28.05.2026-17.10"
RUN_B_ID = "seyitkaangunes_28.05.2026-17.51"
PREDICTION_FILE = "selected_blend_predictions.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze OOF errors against missingness patterns.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--run-a-family", default="ensemble")
    parser.add_argument("--run-a-id", default=RUN_A_ID)
    parser.add_argument("--run-a-label", default="f1_safe_17_10")
    parser.add_argument("--run-b-family", default="ensemble")
    parser.add_argument("--run-b-id", default=RUN_B_ID)
    parser.add_argument("--run-b-label", default="mcc_improved_17_51")
    parser.add_argument("--prediction-file", default=PREDICTION_FILE)
    parser.add_argument(
        "--prediction-column",
        default="blend_y_pred_best_mcc",
        choices=["blend_y_pred_05", "blend_y_pred_best_f1", "blend_y_pred_best_mcc"],
        help="Decision column used for error comparison.",
    )
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def run_dir(args: argparse.Namespace) -> Path:
    stamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    return ROOT / "analysis" / f"{safe_slug(args.github_login)}_{stamp}"


def read_predictions(family: str, run_id: str, prediction_file: str, label: str, pred_col: str) -> pd.DataFrame:
    path = ROOT / family / run_id / prediction_file
    df = pd.read_csv(path)
    required = {"dataset", "fold", "Variant_ID", "y_true", "blend_y_prob", pred_col}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    keep_cols = [
        "dataset",
        "fold",
        "Variant_ID",
        "y_true",
        "blend_y_prob",
        pred_col,
        "blend",
        "source_transform",
        "best_f1_threshold",
        "best_mcc_threshold",
    ]
    keep_cols = [col for col in keep_cols if col in df.columns]
    out = df[keep_cols].copy()
    rename = {
        "blend_y_prob": f"{label}_prob",
        pred_col: f"{label}_pred",
        "blend": f"{label}_blend",
        "source_transform": f"{label}_source_transform",
        "best_f1_threshold": f"{label}_best_f1_threshold",
        "best_mcc_threshold": f"{label}_best_mcc_threshold",
    }
    return out.rename(columns=rename)


def combine_predictions(args: argparse.Namespace) -> pd.DataFrame:
    a = read_predictions(args.run_a_family, args.run_a_id, args.prediction_file, "a", args.prediction_column)
    b = read_predictions(args.run_b_family, args.run_b_id, args.prediction_file, "b", args.prediction_column)
    merged = a.merge(b, on=["dataset", "fold", "Variant_ID", "y_true"], how="inner", validate="one_to_one")
    if len(merged) != len(a) or len(merged) != len(b):
        raise ValueError(f"Prediction alignment changed row count: a={len(a)} b={len(b)} merged={len(merged)}")
    return merged


def raw_feature_frame() -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    frames = load_frames()
    parts: list[pd.DataFrame] = []
    for dataset, df in frames.items():
        part = df.copy()
        part.insert(0, "dataset", dataset)
        part = part.rename(columns={"Label": "raw_label"})
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)
    feature_cols = [col for col in raw.columns if col not in {"dataset", "Variant_ID", "raw_label"}]
    numeric_cols = [col for col in feature_cols if pd.api.types.is_numeric_dtype(raw[col])]
    categorical_cols = [col for col in feature_cols if col not in numeric_cols]
    return raw, feature_cols, numeric_cols, categorical_cols


def prefix_of(col: str) -> str:
    return col.split("_", 1)[0] if "_" in col else col


def add_missingness_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, list[str], dict[str, list[str]]]:
    missing = df[feature_cols].isna()
    out = pd.DataFrame(index=df.index)
    out["missing_total_count"] = missing.sum(axis=1).astype(float)
    out["missing_total_rate"] = missing.mean(axis=1).astype(float)

    prefix_cols: dict[str, list[str]] = {}
    for col in feature_cols:
        prefix_cols.setdefault(prefix_of(col), []).append(col)
    for prefix, cols in sorted(prefix_cols.items()):
        out[f"missing_{prefix}_count"] = missing[cols].sum(axis=1).astype(float)
        out[f"missing_{prefix}_rate"] = missing[cols].mean(axis=1).astype(float)

    if numeric_cols:
        out["missing_numeric_count"] = missing[numeric_cols].sum(axis=1).astype(float)
        out["missing_numeric_rate"] = missing[numeric_cols].mean(axis=1).astype(float)
    else:
        out["missing_numeric_count"] = 0.0
        out["missing_numeric_rate"] = 0.0

    if categorical_cols:
        out["missing_categorical_count"] = missing[categorical_cols].sum(axis=1).astype(float)
        out["missing_categorical_rate"] = missing[categorical_cols].mean(axis=1).astype(float)
    else:
        out["missing_categorical_count"] = 0.0
        out["missing_categorical_rate"] = 0.0

    mask_cols = [f"miss__{col}" for col in feature_cols]
    mask_df = missing[feature_cols].astype(np.int8)
    mask_df.columns = mask_cols
    out = pd.concat([out, mask_df], axis=1).copy()

    return out, mask_cols, prefix_cols


def status(y_true: pd.Series, y_pred: pd.Series) -> pd.Series:
    y = y_true.to_numpy()
    pred = y_pred.to_numpy()
    values = np.full(len(y), "TN", dtype=object)
    values[(y == 1) & (pred == 1)] = "TP"
    values[(y == 0) & (pred == 1)] = "FP"
    values[(y == 1) & (pred == 0)] = "FN"
    return pd.Series(values, index=y_true.index)


def comparison_label(row: pd.Series) -> str:
    a_correct = row["a_pred"] == row["y_true"]
    b_correct = row["b_pred"] == row["y_true"]
    if a_correct and b_correct:
        return "both_correct"
    if (not a_correct) and (not b_correct):
        return "both_wrong_same" if row["a_status"] == row["b_status"] else "both_wrong_different"
    if (not a_correct) and b_correct:
        if row["a_status"] == "FP" and row["b_status"] == "TN":
            return "fp_fixed_by_b"
        if row["a_status"] == "FN" and row["b_status"] == "TP":
            return "fn_fixed_by_b"
        return "b_correct_a_wrong"
    if a_correct and (not b_correct):
        if row["a_status"] == "TN" and row["b_status"] == "FP":
            return "fp_added_by_b"
        if row["a_status"] == "TP" and row["b_status"] == "FN":
            return "fn_added_by_b"
        return "a_correct_b_wrong"
    return "unknown"


def enriched_frame(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str], list[str], dict[str, list[str]]]:
    pred = combine_predictions(args)
    raw, feature_cols, numeric_cols, categorical_cols = raw_feature_frame()
    missing_features, mask_cols, prefix_cols = add_missingness_features(raw, feature_cols, numeric_cols, categorical_cols)
    raw_keys = raw[["dataset", "Variant_ID", "raw_label"]].copy()
    raw_missing = pd.concat([raw_keys, missing_features], axis=1)
    merged = pred.merge(raw_missing, on=["dataset", "Variant_ID"], how="left", validate="one_to_one")
    if merged["raw_label"].isna().any():
        raise ValueError("Some prediction rows could not be matched to raw frames.")
    if not (merged["raw_label"].astype(int).to_numpy() == merged["y_true"].astype(int).to_numpy()).all():
        raise ValueError("Raw labels and prediction labels are not aligned.")

    merged["a_pred"] = merged["a_pred"].astype(int)
    merged["b_pred"] = merged["b_pred"].astype(int)
    merged["a_status"] = status(merged["y_true"], merged["a_pred"])
    merged["b_status"] = status(merged["y_true"], merged["b_pred"])
    merged["a_error"] = (merged["a_pred"] != merged["y_true"]).astype(int)
    merged["b_error"] = (merged["b_pred"] != merged["y_true"]).astype(int)
    merged["comparison"] = merged.apply(comparison_label, axis=1)
    return merged, feature_cols, mask_cols, prefix_cols


def aggregate_mean(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    return (
        df.groupby(group_cols, dropna=False)
        .agg(
            rows=("y_true", "size"),
            positive_rate=("y_true", "mean"),
            a_error_rate=("a_error", "mean"),
            b_error_rate=("b_error", "mean"),
            a_prob_mean=("a_prob", "mean"),
            b_prob_mean=("b_prob", "mean"),
            **{f"{col}_mean": (col, "mean") for col in value_cols},
        )
        .reset_index()
        .sort_values(group_cols + ["rows"], ascending=[True] * len(group_cols) + [False])
    )


def pattern_hash(mask: np.ndarray) -> str:
    packed = np.packbits(mask.astype(np.uint8))
    return hashlib.sha1(packed.tobytes()).hexdigest()[:16]


def top_missing_patterns(df: pd.DataFrame, mask_cols: list[str]) -> pd.DataFrame:
    masks = df[mask_cols].to_numpy(dtype=np.uint8)
    pattern_ids = [pattern_hash(row) for row in masks]
    tmp = df[["dataset", "y_true", "a_error", "b_error", "missing_total_rate", "comparison"]].copy()
    tmp["missing_pattern_id"] = pattern_ids
    grouped = (
        tmp.groupby(["dataset", "missing_pattern_id"], dropna=False)
        .agg(
            rows=("y_true", "size"),
            positive_rate=("y_true", "mean"),
            a_error_rate=("a_error", "mean"),
            b_error_rate=("b_error", "mean"),
            missing_total_rate=("missing_total_rate", "mean"),
            comparisons=("comparison", lambda x: ",".join(sorted(pd.Series(x).value_counts().head(3).index))),
        )
        .reset_index()
    )
    return grouped.sort_values(["rows", "dataset"], ascending=[False, True])


def rate(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else float("nan")


def column_error_deltas(df: pd.DataFrame, feature_cols: list[str], mask_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    col_pairs = list(zip(feature_cols, mask_cols))
    for dataset, part in df.groupby("dataset"):
        for run in ["a", "b"]:
            status_col = f"{run}_status"
            for feature_col, mask_col in col_pairs:
                miss = part[mask_col].astype(float)
                neg_fp = miss[(part["y_true"] == 0) & (part[status_col] == "FP")]
                neg_tn = miss[(part["y_true"] == 0) & (part[status_col] == "TN")]
                pos_fn = miss[(part["y_true"] == 1) & (part[status_col] == "FN")]
                pos_tp = miss[(part["y_true"] == 1) & (part[status_col] == "TP")]
                rows.append(
                    {
                        "dataset": dataset,
                        "run": run,
                        "feature": feature_col,
                        "prefix": prefix_of(feature_col),
                        "fp_missing_rate": rate(neg_fp),
                        "tn_missing_rate": rate(neg_tn),
                        "fp_minus_tn": rate(neg_fp) - rate(neg_tn),
                        "fn_missing_rate": rate(pos_fn),
                        "tp_missing_rate": rate(pos_tp),
                        "fn_minus_tp": rate(pos_fn) - rate(pos_tp),
                        "fp_rows": int(len(neg_fp)),
                        "tn_rows": int(len(neg_tn)),
                        "fn_rows": int(len(pos_fn)),
                        "tp_rows": int(len(pos_tp)),
                    }
                )
    out = pd.DataFrame(rows)
    out["max_abs_delta"] = out[["fp_minus_tn", "fn_minus_tp"]].abs().max(axis=1)
    return out.sort_values(["max_abs_delta", "dataset", "run"], ascending=[False, True, True])


def exact_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    best = exact_best_thresholds(y_true.astype(int), y_prob.astype(float))
    out: dict[str, Any] = {
        "threshold_05": 0.5,
        "best_f1_threshold": best["best_f1_threshold"],
        "best_mcc_threshold": best["best_mcc_threshold"],
    }
    for label, metric_key, count_key in [
        ("05", "metrics_05", "counts_05"),
        ("best_f1", "best_f1_metrics", "best_f1_counts"),
        ("best_mcc", "best_mcc_metrics", "best_mcc_counts"),
    ]:
        for key, value in best[metric_key].items():
            out[f"{label}_{key}"] = value
        for key, value in best[count_key].items():
            out[f"{label}_{key}"] = value
    out["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    out["pr_auc"] = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    return out


def fit_missingness_only_models(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = {
        "missing_logistic_balanced": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="liblinear",
                random_state=42,
            ),
        ),
        "missing_hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=0.1,
            random_state=42,
        ),
    }

    prediction_parts: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    for model_name, model in models.items():
        model_preds: list[pd.DataFrame] = []
        for dataset, part in df.groupby("dataset"):
            part = part.sort_values(["fold", "Variant_ID"]).copy()
            y = part["y_true"].astype(int).to_numpy()
            X = part[feature_cols].astype(float).to_numpy()
            probs = np.full(len(part), np.nan, dtype=float)
            for fold in sorted(part["fold"].unique()):
                train_idx = part["fold"].to_numpy() != fold
                valid_idx = part["fold"].to_numpy() == fold
                if len(np.unique(y[train_idx])) < 2:
                    probs[valid_idx] = float(y[train_idx].mean())
                    continue
                fitted = model.fit(X[train_idx], y[train_idx])
                probs[valid_idx] = fitted.predict_proba(X[valid_idx])[:, 1]
            pred_part = part[["dataset", "fold", "Variant_ID", "y_true"]].copy()
            pred_part["model"] = model_name
            pred_part["y_prob"] = probs
            model_preds.append(pred_part)

            row = {"model": model_name, "scope": dataset}
            row.update(exact_metrics(y, probs))
            summary_rows.append(row)

        model_pred_df = pd.concat(model_preds, ignore_index=True)
        prediction_parts.append(model_pred_df)
        for scope, scoped in [("pooled", model_pred_df)]:
            row = {"model": model_name, "scope": scope}
            row.update(exact_metrics(scoped["y_true"].to_numpy(), scoped["y_prob"].to_numpy()))
            summary_rows.append(row)

        dataset_rows = [row for row in summary_rows if row["model"] == model_name and row["scope"] not in {"pooled", "macro_mean"}]
        metric_cols = [col for col in dataset_rows[0] if col not in {"model", "scope"}]
        macro = {"model": model_name, "scope": "macro_mean"}
        for col in metric_cols:
            values = [float(row[col]) for row in dataset_rows]
            macro[col] = float(np.nanmean(values))
        summary_rows.append(macro)

    predictions = pd.concat(prediction_parts, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    ordered_scopes = {"master": 0, "cftr": 1, "pah": 2, "kanser": 3, "macro_mean": 4, "pooled": 5}
    summary["_scope_order"] = summary["scope"].map(ordered_scopes).fillna(99)
    summary = summary.sort_values(["model", "_scope_order"]).drop(columns="_scope_order")
    return predictions, summary


def confusion_delta(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scope, part in [("pooled", df), *list(df.groupby("dataset"))]:
        for run in ["a", "b"]:
            counts = part[f"{run}_status"].value_counts().to_dict()
            row = {
                "scope": scope,
                "run": run,
                "tn": int(counts.get("TN", 0)),
                "fp": int(counts.get("FP", 0)),
                "fn": int(counts.get("FN", 0)),
                "tp": int(counts.get("TP", 0)),
            }
            row.update(metrics_from_counts({"tn": row["tn"], "fp": row["fp"], "fn": row["fn"], "tp": row["tp"]}))
            rows.append(row)
    out = pd.DataFrame(rows)
    return out


def write_notes(
    out_dir: Path,
    args: argparse.Namespace,
    df: pd.DataFrame,
    group_summary: pd.DataFrame,
    missing_model_summary: pd.DataFrame,
    column_deltas: pd.DataFrame,
) -> None:
    transition_counts = df["comparison"].value_counts().to_dict()
    pooled = confusion_delta(df)
    a_pooled = pooled[(pooled["scope"] == "pooled") & (pooled["run"] == "a")].iloc[0]
    b_pooled = pooled[(pooled["scope"] == "pooled") & (pooled["run"] == "b")].iloc[0]
    best_missing = missing_model_summary[missing_model_summary["scope"].eq("pooled")].sort_values("best_mcc_mcc", ascending=False).head(1)

    lines = [
        "# Error and missingness analysis",
        "",
        "## Compared runs",
        "",
        f"- Run A: `{args.run_a_family}/{args.run_a_id}` as `{args.run_a_label}`",
        f"- Run B: `{args.run_b_family}/{args.run_b_id}` as `{args.run_b_label}`",
        f"- Decision column: `{args.prediction_column}`",
        "",
        "## Pooled decision delta",
        "",
        f"- Run A confusion: TN={int(a_pooled['tn'])}, FP={int(a_pooled['fp'])}, FN={int(a_pooled['fn'])}, TP={int(a_pooled['tp'])}",
        f"- Run B confusion: TN={int(b_pooled['tn'])}, FP={int(b_pooled['fp'])}, FN={int(b_pooled['fn'])}, TP={int(b_pooled['tp'])}",
        f"- Delta B-A: FP={int(b_pooled['fp'] - a_pooled['fp'])}, FN={int(b_pooled['fn'] - a_pooled['fn'])}, MCC={b_pooled['mcc'] - a_pooled['mcc']:.6f}, F1={b_pooled['f1'] - a_pooled['f1']:.6f}",
        "",
        "## Transition counts",
        "",
    ]
    for key, value in sorted(transition_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"- {key}: {value}")

    lines.extend(
        [
            "",
            "## Missingness-only signal",
            "",
        ]
    )
    if not best_missing.empty:
        row = best_missing.iloc[0]
        lines.append(
            f"- Best pooled missingness-only model: `{row['model']}` with best-MCC={row['best_mcc_mcc']:.6f}, best-F1={row['best_f1_f1']:.6f}, ROC-AUC={row['roc_auc']:.6f}."
        )
    lines.extend(
        [
            "- If missingness-only scores are materially above random, NaN pattern is itself label signal and should be preserved/engineered instead of blindly imputed away.",
            "",
            "## Files",
            "",
            "- `row_error_missingness.csv`: row-level statuses, transitions, probabilities, and missingness features.",
            "- `comparison_missingness_summary.csv`: transition groups by dataset.",
            "- `status_missingness_summary.csv`: TP/TN/FP/FN groups by dataset and run.",
            "- `top_missing_patterns.csv`: most common full missingness masks.",
            "- `missingness_only_summary.csv`: OOF metrics using only missingness features.",
            "- `missingness_error_column_deltas.csv`: columns where missingness differs most between FP/TN or FN/TP.",
            "",
            "## Top column-level leads",
            "",
        ]
    )
    top_cols = column_deltas.head(15)
    for _, row in top_cols.iterrows():
        lines.append(
            f"- {row['dataset']} run={row['run']} `{row['feature']}`: fp_minus_tn={row['fp_minus_tn']:.3f}, fn_minus_tp={row['fn_minus_tp']:.3f}"
        )

    lines.extend(
        [
            "",
            "## Actionable reading",
            "",
            "B mainly trades some additional FN for fewer FP. The next useful experiments should target this boundary explicitly: use row/prefix missingness as meta-features, train a small error-correction/meta-classifier on blended probabilities plus missingness, and search dataset-specific thresholds under a minimum F1 constraint.",
        ]
    )
    (out_dir / "experiment_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = run_dir(args)
    out_dir.mkdir(parents=True, exist_ok=False)

    df, feature_cols, mask_cols, prefix_cols = enriched_frame(args)
    summary_missing_cols = [
        col
        for col in df.columns
        if col.startswith("missing_") and (col.endswith("_rate") or col.endswith("_count"))
    ]

    row_cols = [
        "dataset",
        "fold",
        "Variant_ID",
        "y_true",
        "a_prob",
        "b_prob",
        "a_pred",
        "b_pred",
        "a_status",
        "b_status",
        "comparison",
        *summary_missing_cols,
    ]
    df[row_cols].to_csv(out_dir / "row_error_missingness.csv", index=False)

    comparison_summary = aggregate_mean(df, ["dataset", "comparison"], summary_missing_cols)
    comparison_summary.to_csv(out_dir / "comparison_missingness_summary.csv", index=False)

    status_parts = []
    for run in ["a", "b"]:
        tmp = df.rename(columns={f"{run}_status": "status"}).copy()
        tmp["run"] = run
        status_parts.append(aggregate_mean(tmp, ["dataset", "run", "status"], summary_missing_cols))
    status_summary = pd.concat(status_parts, ignore_index=True)
    status_summary.to_csv(out_dir / "status_missingness_summary.csv", index=False)

    top_patterns = top_missing_patterns(df, mask_cols)
    top_patterns.to_csv(out_dir / "top_missing_patterns.csv", index=False)

    column_deltas = column_error_deltas(df, feature_cols, mask_cols)
    column_deltas.to_csv(out_dir / "missingness_error_column_deltas.csv", index=False)

    missing_model_features = [col for col in summary_missing_cols if col in df.columns] + mask_cols
    missing_predictions, missing_summary = fit_missingness_only_models(df, missing_model_features)
    missing_predictions.to_csv(out_dir / "missingness_only_predictions.csv", index=False)
    missing_summary.to_csv(out_dir / "missingness_only_summary.csv", index=False)

    confusion_delta(df).to_csv(out_dir / "confusion_by_run_scope.csv", index=False)

    params = {
        "run_a": {"family": args.run_a_family, "id": args.run_a_id, "label": args.run_a_label},
        "run_b": {"family": args.run_b_family, "id": args.run_b_id, "label": args.run_b_label},
        "prediction_file": args.prediction_file,
        "prediction_column": args.prediction_column,
        "feature_count": len(feature_cols),
        "missing_mask_feature_count": len(mask_cols),
        "prefix_counts": {prefix: len(cols) for prefix, cols in sorted(prefix_cols.items())},
        "missingness_only_models": {
            "missing_logistic_balanced": {
                "type": "StandardScaler + LogisticRegression",
                "class_weight": "balanced",
                "solver": "liblinear",
                "max_iter": 2000,
                "random_state": 42,
            },
            "missing_hist_gradient_boosting": {
                "type": "HistGradientBoostingClassifier",
                "max_iter": 200,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "l2_regularization": 0.1,
                "random_state": 42,
            },
        },
    }
    (out_dir / "analysis_params.json").write_text(json.dumps(params, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    write_notes(out_dir, args, df, comparison_summary, missing_summary, column_deltas)
    print(out_dir)


if __name__ == "__main__":
    main()
