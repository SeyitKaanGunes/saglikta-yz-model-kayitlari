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

from optimize_prior_shift_thresholds import (
    ROOT,
    evaluate_thresholds,
    normalize_source_threshold,
    prior_col,
    select_panel_thresholds,
    summarize_selected,
)


KEY_COLS = ["dataset", "fold", "Variant_ID", "y_true"]
DEFAULT_REFERENCE_RUN = ROOT / "ensemble" / "alperen_04.06.2026-22.25_second_order_kanser_overlay"
DEFAULT_CURRENT_RUN = "ensemble/alperen_05.06.2026-00.58_registry_stack_fn0"
DEFAULT_CANDIDATES = [
    DEFAULT_CURRENT_RUN,
    "ensemble/alperen_05.06.2026-00.02_registry_stack_fn2",
    "analysis/alperen_04.06.2026-23.36_registry_stack_logreg_full_registry_stacking_exploration",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate promoted registry candidates on a fixed pseudo-hidden holdout. "
            "Panel thresholds are selected only on the non-holdout development split."
        )
    )
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--reference-run", default=str(DEFAULT_REFERENCE_RUN))
    parser.add_argument("--current-default-run", default=DEFAULT_CURRENT_RUN)
    parser.add_argument("--candidate-run", action="append", default=[])
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--split-seed", type=int, default=20260605)
    parser.add_argument("--primary-prior", type=float, default=0.80)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument("--max-f1-drop", type=float, default=0.002)
    parser.add_argument("--max-mcc-drop", type=float, default=0.005)
    parser.add_argument("--max-fn-delta", type=int, default=0)
    parser.add_argument("--max-expected-f1-drop", type=float, default=0.005)
    parser.add_argument("--max-observed-f1-drop", type=float, default=0.005)
    parser.add_argument("--max-recall-drop", type=float, default=0.030)
    parser.add_argument("--min-recall", type=float, default=0.90)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "unknown"


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def resolve_run_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def run_label(path: Path, fallback: str = "reference") -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return fallback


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


def stable_score(dataset: str, variant_id: Any, y_true: Any, seed: int) -> int:
    key = f"{seed}|{dataset}|{variant_id}|{y_true}".encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:16], 16)


def assign_frozen_holdout(predictions: pd.DataFrame, holdout_fraction: float, seed: int) -> pd.DataFrame:
    if not 0.0 < holdout_fraction < 0.5:
        raise ValueError("holdout_fraction must be > 0 and < 0.5")

    out = predictions.copy()
    out["split"] = "dev"
    holdout_indices: list[Any] = []
    for (_, _), group in out.groupby(["dataset", "y_true"], sort=True):
        n_rows = len(group)
        if n_rows < 2:
            continue
        holdout_count = min(n_rows - 1, max(1, int(round(n_rows * holdout_fraction))))
        scores = group.apply(lambda row: stable_score(row["dataset"], row["Variant_ID"], row["y_true"], seed), axis=1)
        holdout_indices.extend(scores.sort_values().index[:holdout_count].tolist())

    out.loc[holdout_indices, "split"] = "holdout"
    return out


def validate_split(assigned: pd.DataFrame) -> None:
    counts = assigned.groupby(["dataset", "split", "y_true"]).size().unstack("y_true", fill_value=0)
    missing = counts[(counts.get(0, 0) == 0) | (counts.get(1, 0) == 0)]
    if not missing.empty:
        raise ValueError(f"Frozen split lacks both classes in at least one panel/split:\n{missing}")


def select_dev_thresholds(
    dev_predictions: pd.DataFrame,
    priors: list[float],
    args: argparse.Namespace,
) -> pd.DataFrame:
    threshold_frontier = evaluate_thresholds(dev_predictions, priors)
    selected = select_panel_thresholds(
        threshold_frontier,
        dev_predictions,
        primary_prior=args.primary_prior,
        max_expected_f1_drop=args.max_expected_f1_drop,
        max_observed_f1_drop=args.max_observed_f1_drop,
        max_recall_drop=args.max_recall_drop,
        min_recall=args.min_recall,
    )
    return selected


def apply_thresholds(predictions: pd.DataFrame, selected_thresholds: pd.DataFrame) -> pd.DataFrame:
    selected = selected_thresholds[selected_thresholds["strategy"].eq("f1_preserving_prior_mcc_guarded")]
    thresholds = selected.set_index("dataset")["threshold"].to_dict()
    missing = sorted(set(predictions["dataset"].unique()) - set(thresholds))
    if missing:
        raise ValueError(f"Missing selected thresholds for datasets: {missing}")
    out = predictions.copy()
    out["prior_aware_threshold"] = out["dataset"].map(thresholds).astype(float)
    out["prior_aware_y_pred"] = (out["blend_y_prob"] >= out["prior_aware_threshold"]).astype(int)
    out["threshold_policy"] = "dev_selected_f1_preserving_prior_mcc_guarded"
    return out


def evaluate_run(
    label: str,
    predictions: pd.DataFrame,
    priors: list[float],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dev = predictions[predictions["split"].eq("dev")].copy()
    holdout = predictions[predictions["split"].eq("holdout")].copy()
    selected = select_dev_thresholds(dev, priors, args)
    selected.insert(0, "run", label)

    summaries: list[pd.DataFrame] = []
    for phase, frame in [("dev", dev), ("holdout", holdout)]:
        scored = apply_thresholds(frame, selected)
        summary = summarize_selected(scored, priors)
        summary.insert(0, "phase", phase)
        summary.insert(0, "run", label)
        summaries.append(summary)

    holdout_scored = apply_thresholds(holdout, selected)
    holdout_scored.insert(0, "run", label)
    return pd.concat(summaries, ignore_index=True), selected, holdout_scored


def build_deltas(metrics: pd.DataFrame, reference_label: str) -> pd.DataFrame:
    metric_cols = [
        "f1",
        "mcc",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_prior_80",
        "mcc_prior_80",
        "precision_prior_80",
        "fp",
        "fn",
        "tp",
        "tn",
    ]
    available = [col for col in metric_cols if col in metrics.columns]
    ref = metrics[metrics["run"].eq(reference_label)][["phase", "scope", *available]].copy()
    ref = ref.rename(columns={col: f"{col}_reference" for col in available})
    out = metrics.merge(ref, on=["phase", "scope"], how="left")
    for col in available:
        out[f"{col}_delta"] = out[col] - out[f"{col}_reference"]
    return out


def build_prediction_changes(holdout_predictions: pd.DataFrame, reference_label: str) -> pd.DataFrame:
    ref = holdout_predictions[holdout_predictions["run"].eq(reference_label)].copy()
    rows: list[pd.DataFrame] = []
    for label, candidate in holdout_predictions.groupby("run", sort=True):
        if label == reference_label:
            continue
        merged = ref[KEY_COLS + ["blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred"]].merge(
            candidate[KEY_COLS + ["blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred"]],
            on=KEY_COLS,
            suffixes=("_reference", "_candidate"),
            validate="one_to_one",
        )
        merged["candidate_run"] = label
        merged["changed"] = merged["prior_aware_y_pred_reference"].ne(merged["prior_aware_y_pred_candidate"])
        merged["reference_error"] = merged["prior_aware_y_pred_reference"].ne(merged["y_true"])
        merged["candidate_error"] = merged["prior_aware_y_pred_candidate"].ne(merged["y_true"])
        merged["change_type"] = "unchanged"
        merged.loc[merged["changed"] & merged["reference_error"] & ~merged["candidate_error"], "change_type"] = "fixed_error"
        merged.loc[merged["changed"] & ~merged["reference_error"] & merged["candidate_error"], "change_type"] = "new_error"
        merged.loc[merged["changed"] & merged["reference_error"] & merged["candidate_error"], "change_type"] = "error_flip"
        rows.append(merged)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize_prediction_changes(changes: pd.DataFrame) -> pd.DataFrame:
    if changes.empty:
        return pd.DataFrame(
            columns=[
                "candidate_run",
                "changed_prediction_count",
                "fixed_error_count",
                "new_error_count",
                "error_flip_count",
            ]
        )
    rows: list[dict[str, Any]] = []
    for candidate, group in changes.groupby("candidate_run", sort=True):
        changed = group[group["changed"].astype(bool)]
        rows.append(
            {
                "candidate_run": candidate,
                "changed_prediction_count": int(len(changed)),
                "fixed_error_count": int((changed["change_type"] == "fixed_error").sum()),
                "new_error_count": int((changed["change_type"] == "new_error").sum()),
                "error_flip_count": int((changed["change_type"] == "error_flip").sum()),
            }
        )
    return pd.DataFrame(rows)


def choose_default_decision(
    metrics: pd.DataFrame,
    current_default_run: str,
    reference_label: str,
    primary_prior: float,
    max_f1_drop: float,
    max_mcc_drop: float,
    max_fn_delta: int,
    change_summary: pd.DataFrame | None = None,
) -> dict[str, Any]:
    scope_rows = metrics[(metrics["phase"].eq("holdout")) & (metrics["scope"].eq("pooled_all_rows"))].copy()
    reference_rows = scope_rows[scope_rows["run"].eq(reference_label)]
    current_rows = scope_rows[scope_rows["run"].eq(current_default_run)]
    if reference_rows.empty:
        raise ValueError(f"Missing reference holdout row: {reference_label}")
    if current_rows.empty:
        raise ValueError(f"Missing current default holdout row: {current_default_run}")
    reference = reference_rows.iloc[0]
    current = current_rows.iloc[0]
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    f1_delta = float(current[f1_col] - reference[f1_col])
    mcc_delta = float(current[mcc_col] - reference[mcc_col])
    fn_delta = int(current["fn"] - reference["fn"])
    current_validated = f1_delta >= -max_f1_drop and mcc_delta >= -max_mcc_drop and fn_delta <= max_fn_delta
    current_changes = pd.Series(
        {
            "changed_prediction_count": 0,
            "fixed_error_count": 0,
            "new_error_count": 0,
            "error_flip_count": 0,
        }
    )
    if change_summary is not None and not change_summary.empty:
        rows = change_summary[change_summary["candidate_run"].eq(current_default_run)]
        if not rows.empty:
            current_changes = rows.iloc[0]

    evidence_label = "holdout_lift_observed"
    if (
        float(current_changes["fixed_error_count"]) == 0
        and f1_delta == 0.0
        and mcc_delta == 0.0
        and fn_delta == 0
    ):
        evidence_label = "no_holdout_degradation_only"
    elif not current_validated:
        evidence_label = "holdout_degradation_observed"

    return {
        "recommendation": "keep_current_default" if current_validated else "fallback_to_reference",
        "selected_default": current_default_run if current_validated else reference_label,
        "evidence_label": evidence_label,
        "reference_run": reference_label,
        "current_default_run": current_default_run,
        "scope": "pooled_all_rows",
        "primary_prior": primary_prior,
        "holdout_f1_delta": f1_delta,
        "holdout_mcc_delta": mcc_delta,
        "holdout_specificity_delta": float(current["specificity"] - reference["specificity"]),
        "holdout_fp_delta": int(current["fp"] - reference["fp"]),
        "holdout_fn_delta": fn_delta,
        "holdout_changed_prediction_count": int(current_changes["changed_prediction_count"]),
        "holdout_fixed_error_count": int(current_changes["fixed_error_count"]),
        "holdout_new_error_count": int(current_changes["new_error_count"]),
        "holdout_error_flip_count": int(current_changes["error_flip_count"]),
        "max_f1_drop": max_f1_drop,
        "max_mcc_drop": max_mcc_drop,
        "max_fn_delta": max_fn_delta,
    }


def write_notes(
    output_dir: Path,
    decision: dict[str, Any],
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    change_summary: pd.DataFrame,
    split_counts: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    f1_col = prior_col("f1", args.primary_prior)
    mcc_col = prior_col("mcc", args.primary_prior)

    def table(frame: pd.DataFrame, cols: list[str]) -> str:
        view = frame[cols].copy()
        for col in view.columns:
            if pd.api.types.is_float_dtype(view[col]):
                view[col] = view[col].map(lambda value: f"{float(value):.6f}")
        return view.to_markdown(index=False)

    holdout = metrics[(metrics["phase"].eq("holdout")) & (metrics["scope"].isin(["macro_equal_panel", "pooled_all_rows"]))].copy()
    holdout_delta = deltas[(deltas["phase"].eq("holdout")) & (deltas["scope"].eq("pooled_all_rows"))].copy()
    lines = [
        f"# Frozen Pseudo-Hidden Holdout Validation - {output_dir.name}",
        "",
        "## Protocol",
        "",
        f"- Holdout fraction: `{args.holdout_fraction:.2f}`",
        f"- Split seed: `{args.split_seed}`",
        "- Split unit: `dataset + y_true + Variant_ID`, stratified inside each panel and label.",
        "- Thresholds are selected only on the `dev` split and then applied unchanged to the frozen holdout.",
        "- This is stronger than an all-OOF fold audit, but it is still pseudo-hidden because candidates were created before this audit.",
        "",
        "## Decision",
        "",
        f"- Recommendation: `{decision['recommendation']}`",
        f"- Evidence label: `{decision['evidence_label']}`",
        f"- Selected default: `{decision['selected_default']}`",
        f"- Holdout F1@80 delta vs reference: `{decision['holdout_f1_delta']:.6f}`",
        f"- Holdout MCC@80 delta vs reference: `{decision['holdout_mcc_delta']:.6f}`",
        f"- Holdout specificity delta vs reference: `{decision['holdout_specificity_delta']:.6f}`",
        f"- Holdout FP/FN delta vs reference: `{decision['holdout_fp_delta']}/{decision['holdout_fn_delta']}`",
        f"- Current default changed/fixed/new-error counts: `{decision['holdout_changed_prediction_count']}/{decision['holdout_fixed_error_count']}/{decision['holdout_new_error_count']}`",
        "",
        "## Split Counts",
        "",
        split_counts.to_markdown(index=False),
        "",
        "## Holdout Summary",
        "",
        table(holdout, ["run", "scope", f1_col, mcc_col, "specificity", "recall", "fp", "fn"]),
        "",
        "## Holdout Delta vs Reference",
        "",
        table(holdout_delta, ["run", f"{f1_col}_delta", f"{mcc_col}_delta", "specificity_delta", "fp_delta", "fn_delta"]),
        "",
        "## Holdout Prediction Change Summary",
        "",
        change_summary.to_markdown(index=False) if not change_summary.empty else "No candidate prediction changes on holdout.",
        "",
    ]
    (output_dir / "experiment_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    output_dir = ROOT / "analysis" / f"{safe_slug(args.github_login)}_{safe_slug(timestamp)}_frozen_holdout_validation"
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    priors = parse_float_list(args.priors)
    if args.primary_prior not in priors:
        priors = sorted(set([*priors, args.primary_prior]))

    reference_run = resolve_run_path(args.reference_run)
    current_default_path = resolve_run_path(args.current_default_run)
    current_default_label = run_label(current_default_path)
    candidate_paths = [resolve_run_path(item) for item in (args.candidate_run or DEFAULT_CANDIDATES)]
    candidate_paths = [path for path in candidate_paths if run_label(path) != run_label(reference_run)]
    run_paths = [("reference", reference_run), *[(run_label(path), path) for path in candidate_paths]]

    reference_predictions = load_predictions(reference_run)
    assigned_reference = assign_frozen_holdout(reference_predictions, args.holdout_fraction, args.split_seed)
    validate_split(assigned_reference)
    split_assignment = assigned_reference[KEY_COLS + ["split"]].copy()
    split_counts = (
        split_assignment.groupby(["dataset", "split", "y_true"])
        .size()
        .reset_index(name="n")
        .sort_values(["dataset", "split", "y_true"])
    )

    all_metrics: list[pd.DataFrame] = []
    all_thresholds: list[pd.DataFrame] = []
    all_holdout_predictions: list[pd.DataFrame] = []
    for label, path in run_paths:
        predictions = load_predictions(path)
        predictions = predictions.merge(split_assignment, on=KEY_COLS, how="inner", validate="one_to_one")
        if len(predictions) != len(split_assignment):
            raise ValueError(f"Prediction rows do not align with frozen assignment for {label}")
        metrics, thresholds, holdout_scored = evaluate_run(label, predictions, priors, args)
        all_metrics.append(metrics)
        all_thresholds.append(thresholds)
        all_holdout_predictions.append(holdout_scored)

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    thresholds_df = pd.concat(all_thresholds, ignore_index=True)
    holdout_predictions_df = pd.concat(all_holdout_predictions, ignore_index=True)
    deltas_df = build_deltas(metrics_df, "reference")
    changes_df = build_prediction_changes(holdout_predictions_df, "reference")
    change_summary_df = summarize_prediction_changes(changes_df)
    decision = choose_default_decision(
        metrics_df,
        current_default_run=current_default_label,
        reference_label="reference",
        primary_prior=args.primary_prior,
        max_f1_drop=args.max_f1_drop,
        max_mcc_drop=args.max_mcc_drop,
        max_fn_delta=args.max_fn_delta,
        change_summary=change_summary_df,
    )

    split_assignment.to_csv(output_dir / "holdout_assignment.csv", index=False)
    split_counts.to_csv(output_dir / "holdout_split_counts.csv", index=False)
    thresholds_df.to_csv(output_dir / "dev_selected_thresholds.csv", index=False)
    metrics_df.to_csv(output_dir / "frozen_holdout_metrics.csv", index=False)
    deltas_df.to_csv(output_dir / "frozen_holdout_deltas.csv", index=False)
    changes_df.to_csv(output_dir / "frozen_holdout_prediction_changes.csv", index=False)
    change_summary_df.to_csv(output_dir / "frozen_holdout_change_summary.csv", index=False)
    (output_dir / "frozen_holdout_decision_summary.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    (output_dir / "model_params.json").write_text(
        json.dumps(
            {
                "run_type": "frozen_pseudo_hidden_holdout_validation",
                "reference_run": run_label(reference_run),
                "current_default_run": current_default_label,
                "candidate_runs": [label for label, _ in run_paths if label != "reference"],
                "holdout_fraction": args.holdout_fraction,
                "split_seed": args.split_seed,
                "primary_prior": args.primary_prior,
                "priors": priors,
                "threshold_selection": "dev_only_f1_preserving_prior_mcc_guarded",
                "decision_rule": {
                    "max_f1_drop": args.max_f1_drop,
                    "max_mcc_drop": args.max_mcc_drop,
                    "max_fn_delta": args.max_fn_delta,
                },
                "limitation": "Candidates were generated before this audit; this is a frozen pseudo-hidden validation, not official hidden-test evidence.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_notes(output_dir, decision, metrics_df, deltas_df, change_summary_df, split_counts, args)

    print(f"Wrote {output_dir.relative_to(ROOT)}")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
