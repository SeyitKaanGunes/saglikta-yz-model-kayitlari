from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optimize_prior_shift_thresholds import ROOT, metric_row, normalize_source_threshold, prior_col, summarize_selected


KEY_COLS = ["dataset", "fold", "Variant_ID", "y_true"]
DEFAULT_REFERENCE_RUN = ROOT / "ensemble" / "alperen_04.06.2026-22.25_second_order_kanser_overlay"
DEFAULT_CANDIDATES = [
    "ensemble/alperen_05.06.2026-00.58_registry_stack_fn0",
    "ensemble/alperen_05.06.2026-00.02_registry_stack_fn2",
    "analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a fold-holdout stress audit for promoted ensemble candidates. "
            "This checks whether candidate deltas are stable across existing OOF folds."
        )
    )
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--reference-run", default=str(DEFAULT_REFERENCE_RUN))
    parser.add_argument("--candidate-run", action="append", default=[], help="Candidate run folder relative to repo root.")
    parser.add_argument("--primary-prior", type=float, default=0.80)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "unknown"


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def load_predictions(run_dir: Path) -> pd.DataFrame:
    predictions_path = run_dir / "selected_blend_predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing selected_blend_predictions.csv: {run_dir}")
    raw = pd.read_csv(predictions_path)
    required = set(KEY_COLS + ["blend_y_prob"])
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns in {predictions_path}: {sorted(missing)}")
    predictions, _ = normalize_source_threshold(raw, predictions_path)
    out = predictions.copy()
    out["dataset"] = out["dataset"].astype(str).str.lower()
    out["fold"] = pd.to_numeric(out["fold"], errors="raise").astype(int)
    out["y_true"] = pd.to_numeric(out["y_true"], errors="raise").astype(int)
    out["blend_y_prob"] = pd.to_numeric(out["blend_y_prob"], errors="raise").astype(float)
    out["selected_threshold"] = pd.to_numeric(out["selected_threshold"], errors="raise").astype(float)
    if out.duplicated(KEY_COLS).any():
        raise ValueError(f"Duplicate prediction keys in {predictions_path}")
    return out


def hard_predictions(predictions: pd.DataFrame) -> pd.Series:
    pred_col_candidates = ["prior_aware_y_pred", "selected_y_pred", "blend_y_pred"]
    for col in pred_col_candidates:
        if col in predictions.columns:
            return pd.to_numeric(predictions[col], errors="raise").astype(int)
    return (predictions["blend_y_prob"] >= predictions["selected_threshold"]).astype(int)


def metric_rows_for(
    run_label: str,
    predictions: pd.DataFrame,
    priors: list[float],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (panel, fold), group in predictions.groupby(["dataset", "fold"], sort=True):
        threshold = float(group["selected_threshold"].median())
        row = metric_row(f"{panel}__fold_{fold}", threshold, group["y_true"].to_numpy(), group["blend_y_prob"].to_numpy(), priors)
        row["run"] = run_label
        row["dataset"] = panel
        row["fold"] = int(fold)
        row["scope_type"] = "panel_fold"
        rows.append(row)
    for panel, group in predictions.groupby("dataset", sort=True):
        threshold = float(group["selected_threshold"].median())
        row = metric_row(panel, threshold, group["y_true"].to_numpy(), group["blend_y_prob"].to_numpy(), priors)
        row["run"] = run_label
        row["dataset"] = panel
        row["fold"] = "all"
        row["scope_type"] = "panel_all"
        rows.append(row)
    pooled = predictions.copy()
    pooled["prior_aware_threshold"] = pooled["selected_threshold"]
    pooled["prior_aware_y_pred"] = hard_predictions(pooled)
    summary = summarize_selected(
        pooled[KEY_COLS + ["blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred"]],
        priors,
    )
    for _, row in summary.iterrows():
        item = row.to_dict()
        item["run"] = run_label
        item["dataset"] = item["scope"]
        item["fold"] = "all"
        item["scope_type"] = "summary_scope"
        rows.append(item)
    return pd.DataFrame(rows)


def delta_rows(reference_metrics: pd.DataFrame, candidate_metrics: pd.DataFrame, candidate_label: str) -> pd.DataFrame:
    key_cols = ["scope_type", "dataset", "fold"]
    ref = reference_metrics.set_index(key_cols)
    cand = candidate_metrics.set_index(key_cols)
    common = cand.index.intersection(ref.index)
    metric_cols = [
        col
        for col in cand.columns
        if col in ref.columns and col not in {"run", "scope"} and pd.api.types.is_numeric_dtype(cand[col])
    ]
    rows: list[dict[str, Any]] = []
    for key in common:
        item = {"candidate_run": candidate_label}
        for col_name, value in zip(key_cols, key):
            item[col_name] = value
        for col in metric_cols:
            item[f"{col}_candidate"] = float(cand.loc[key, col])
            item[f"{col}_reference"] = float(ref.loc[key, col])
            item[f"{col}_delta"] = float(cand.loc[key, col] - ref.loc[key, col])
        rows.append(item)
    return pd.DataFrame(rows)


def prediction_change_rows(reference: pd.DataFrame, candidate: pd.DataFrame, candidate_label: str) -> pd.DataFrame:
    ref = reference[KEY_COLS + ["blend_y_prob", "selected_threshold"]].copy()
    cand = candidate[KEY_COLS + ["blend_y_prob", "selected_threshold"]].copy()
    ref["y_pred"] = hard_predictions(reference).to_numpy()
    cand["y_pred"] = hard_predictions(candidate).to_numpy()
    merged = ref.merge(cand, on=KEY_COLS, suffixes=("_reference", "_candidate"), validate="one_to_one")
    merged["candidate_run"] = candidate_label
    merged["changed"] = merged["y_pred_reference"].ne(merged["y_pred_candidate"])
    merged["reference_error"] = merged["y_pred_reference"].ne(merged["y_true"])
    merged["candidate_error"] = merged["y_pred_candidate"].ne(merged["y_true"])
    merged["change_type"] = "unchanged"
    merged.loc[merged["changed"] & merged["reference_error"] & ~merged["candidate_error"], "change_type"] = "fixed_error"
    merged.loc[merged["changed"] & ~merged["reference_error"] & merged["candidate_error"], "change_type"] = "new_error"
    merged.loc[merged["changed"] & merged["reference_error"] & merged["candidate_error"], "change_type"] = "error_flip"
    merged["prob_delta"] = merged["blend_y_prob_candidate"] - merged["blend_y_prob_reference"]
    merged["abs_prob_delta"] = merged["prob_delta"].abs()
    return merged


def risk_summary(delta_df: pd.DataFrame, changes: pd.DataFrame, primary_prior: float) -> pd.DataFrame:
    f1_col = f"{prior_col('f1', primary_prior)}_delta"
    mcc_col = f"{prior_col('mcc', primary_prior)}_delta"
    rows: list[dict[str, Any]] = []
    for candidate, group in delta_df.groupby("candidate_run", sort=True):
        panel_folds = group[group["scope_type"].eq("panel_fold")].copy()
        pooled = group[(group["scope_type"].eq("summary_scope")) & (group["dataset"].eq("pooled_all_rows"))]
        macro = group[(group["scope_type"].eq("summary_scope")) & (group["dataset"].eq("macro_equal_panel"))]
        change_group = changes[changes["candidate_run"].eq(candidate)]
        changed = change_group[change_group["changed"]]
        item: dict[str, Any] = {
            "candidate_run": candidate,
            "panel_fold_count": int(len(panel_folds)),
            "negative_f1_fold_count": int((panel_folds[f1_col] < 0).sum()) if f1_col in panel_folds else 0,
            "negative_mcc_fold_count": int((panel_folds[mcc_col] < 0).sum()) if mcc_col in panel_folds else 0,
            "changed_prediction_count": int(len(changed)),
            "fixed_error_count": int((changed["change_type"] == "fixed_error").sum()),
            "new_error_count": int((changed["change_type"] == "new_error").sum()),
            "error_flip_count": int((changed["change_type"] == "error_flip").sum()),
            "mean_abs_probability_delta": float(change_group["abs_prob_delta"].mean()),
            "p95_abs_probability_delta": float(change_group["abs_prob_delta"].quantile(0.95)),
        }
        if not pooled.empty:
            row = pooled.iloc[0]
            for col in ["f1_delta", f1_col, "mcc_delta", mcc_col, "specificity_delta", "fp_delta", "fn_delta"]:
                if col in row:
                    item[f"pooled_{col}"] = float(row[col])
        if not macro.empty:
            row = macro.iloc[0]
            for col in ["f1_delta", f1_col, "mcc_delta", mcc_col, "specificity_delta", "fp_delta", "fn_delta"]:
                if col in row:
                    item[f"macro_{col}"] = float(row[col])
        item["risk_label"] = (
            "low_fragility"
            if item.get("pooled_fn_delta", 0) <= 0 and item["new_error_count"] == 0
            else "tradeoff_or_fragile"
        )
        rows.append(item)
    return pd.DataFrame(rows)


def write_notes(output_dir: Path, reference_run: Path, candidates: list[Path], risk: pd.DataFrame) -> None:
    lines = [
        "# Pseudo-Hidden Fold Audit",
        "",
        "## Purpose",
        "",
        "This audit compares promoted ensemble candidates against the reference run across existing OOF folds.",
        "It is a stress test for fragility and fold concentration. It is not a hidden-test result.",
        "",
        "## Reference",
        "",
        f"- `{reference_run.relative_to(ROOT)}`",
        "",
        "## Candidates",
        "",
    ]
    lines.extend(f"- `{candidate.relative_to(ROOT)}`" for candidate in candidates)
    lines.extend(["", "## Risk Summary", ""])
    if risk.empty:
        lines.append("No candidate risk rows were produced.")
    else:
        cols = [
            "candidate_run",
            "risk_label",
            "pooled_f1_prior_80_delta",
            "pooled_mcc_prior_80_delta",
            "pooled_specificity_delta",
            "pooled_fp_delta",
            "pooled_fn_delta",
            "changed_prediction_count",
            "fixed_error_count",
            "new_error_count",
        ]
        present = [col for col in cols if col in risk.columns]
        lines.append(risk[present].to_markdown(index=False))
    lines.extend(
        [
            "",
            "## Interpretation Rule",
            "",
            "- `low_fragility`: no pooled FN increase and no new OOF errors versus reference.",
            "- `tradeoff_or_fragile`: candidate improves some metrics but introduces new errors or FN increase.",
            "",
            "This artifact should be used as a model-registry decision aid, not as final hidden-test evidence.",
        ]
    )
    (output_dir / "experiment_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_name = f"{args.github_login}_{safe_slug(timestamp)}_pseudo_hidden_candidate_audit"
    output_dir = ROOT / "analysis" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    priors = parse_float_list(args.priors)
    reference_run = Path(args.reference_run)
    if not reference_run.is_absolute():
        reference_run = ROOT / reference_run
    candidates = [Path(item) for item in (args.candidate_run or DEFAULT_CANDIDATES)]
    candidates = [candidate if candidate.is_absolute() else ROOT / candidate for candidate in candidates]

    reference_predictions = load_predictions(reference_run)
    reference_metrics = metric_rows_for("reference", reference_predictions, priors)
    all_metrics = [reference_metrics]
    all_deltas: list[pd.DataFrame] = []
    all_changes: list[pd.DataFrame] = []

    for candidate in candidates:
        label = str(candidate.relative_to(ROOT)).replace("\\", "/")
        candidate_predictions = load_predictions(candidate)
        candidate_metrics = metric_rows_for(label, candidate_predictions, priors)
        all_metrics.append(candidate_metrics)
        all_deltas.append(delta_rows(reference_metrics, candidate_metrics, label))
        all_changes.append(prediction_change_rows(reference_predictions, candidate_predictions, label))

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    deltas_df = pd.concat(all_deltas, ignore_index=True)
    changes_df = pd.concat(all_changes, ignore_index=True)
    risk_df = risk_summary(deltas_df, changes_df, args.primary_prior)

    metrics_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    deltas_df.to_csv(output_dir / "fold_metric_deltas.csv", index=False)
    changes_df.to_csv(output_dir / "prediction_changes.csv", index=False)
    risk_df.to_csv(output_dir / "candidate_risk_summary.csv", index=False)
    (output_dir / "model_params.json").write_text(
        json.dumps(
            {
                "run_type": "pseudo_hidden_fold_audit",
                "reference_run": str(reference_run.relative_to(ROOT)),
                "candidate_runs": [str(candidate.relative_to(ROOT)) for candidate in candidates],
                "primary_prior": args.primary_prior,
                "priors": priors,
                "note": "Fold-level stress audit over existing OOF predictions; not hidden-test evidence.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_notes(output_dir, reference_run, candidates, risk_df)
    print(f"Wrote {output_dir.relative_to(ROOT)}")
    if not risk_df.empty:
        print(risk_df.to_string(index=False))


if __name__ == "__main__":
    main()
