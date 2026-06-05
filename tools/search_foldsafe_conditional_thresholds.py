from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optimize_prior_shift_thresholds import ROOT, expected_metrics, metrics_from_counts, prior_col, summarize_selected
from run_error_region_exploration import (
    BASELINE_CANDIDATE,
    DEFAULT_REFERENCE_RUN,
    KEY_COLS,
    base_profile_columns,
    load_frames,
    load_reference_predictions,
    panel_frame,
    parse_float_list,
    parse_panels,
    safe_slug,
)


DEFAULT_PANELS = ["master", "pah"]
DEFAULT_FEATURES = [
    "missing_total_rate",
    "numeric_missing_rate",
    "categorical_missing_rate",
    "missing_al_rate",
    "missing_cat_rate",
    "missing_ek_rate",
    "missing_aa_rate",
    "base_abs_margin",
    "base_entropy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fold-safe conditional threshold search. Threshold offsets are fitted on each "
            "non-validation fold and then applied to that fold's validation rows."
        )
    )
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--reference-run", default=str(DEFAULT_REFERENCE_RUN))
    parser.add_argument("--panels", default=",".join(DEFAULT_PANELS), help="Comma-separated panels or all.")
    parser.add_argument("--features", default=",".join(DEFAULT_FEATURES), help="Comma-separated profile features or all.")
    parser.add_argument("--primary-prior", type=float, default=0.80)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument("--offsets", default="-0.12,-0.08,-0.05,-0.03,0.00,0.03,0.05,0.08,0.12")
    parser.add_argument("--quantiles", default="0.25,0.50,0.75")
    parser.add_argument("--objectives", default="score_first,balanced,specificity_guarded")
    return parser.parse_args()


def parse_name_list(value: str, valid: list[str]) -> list[str]:
    if value.strip().lower() == "all":
        return valid
    requested = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(valid))
    if unknown:
        raise ValueError(f"Unknown names: {unknown}. Valid: {valid}")
    return requested


def candidate_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "_", value)
    return value.strip("_") or "unknown"


def bin_ids(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, values, side="right").astype(int)


def candidate_edges(train_values: np.ndarray, quantiles: list[float]) -> list[tuple[str, np.ndarray]]:
    values = pd.Series(train_values).dropna().to_numpy(dtype=float)
    if len(values) < 10 or len(np.unique(values)) < 3:
        return []

    specs: list[tuple[str, np.ndarray]] = []
    for q in quantiles:
        edge = np.quantile(values, q)
        specs.append((f"q{int(round(q * 100)):02d}", np.array([edge], dtype=float)))

    q33, q66 = np.quantile(values, [0.33, 0.66])
    if q33 < q66:
        specs.append(("q33_q66", np.array([q33, q66], dtype=float)))
    return specs


def offsets_product(offsets: list[float], bins: int) -> list[tuple[float, ...]]:
    if bins == 2:
        return [(a, b) for a in offsets for b in offsets]
    if bins == 3:
        return [(a, b, c) for a in offsets for b in offsets for c in offsets]
    raise ValueError(f"Unsupported bin count: {bins}")


def fixed_prediction_metrics(y_true: np.ndarray, y_pred: np.ndarray, priors: list[float]) -> dict[str, Any]:
    counts = {
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
    }
    metrics = metrics_from_counts(**{key: float(value) for key, value in counts.items()})
    out: dict[str, Any] = {**counts, **metrics}
    for prior in priors:
        expected = expected_metrics(metrics["recall"], metrics["specificity"], prior)
        for key, value in expected.items():
            out[prior_col(key, prior)] = value
    return out


def objective_score(metrics: dict[str, Any], objective: str, primary_prior: float) -> float:
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    if objective == "score_first":
        return float(metrics[f1_col] + 0.12 * metrics[mcc_col] + 0.015 * metrics["specificity"])
    if objective == "balanced":
        return float(metrics[f1_col] + 0.25 * metrics[mcc_col] + 0.050 * metrics["specificity"])
    if objective == "specificity_guarded":
        return float(metrics[f1_col] + 0.22 * metrics[mcc_col] + 0.090 * metrics["specificity"])
    raise ValueError(f"Unknown objective: {objective}")


def select_offsets(
    train: pd.DataFrame,
    feature: str,
    edges: np.ndarray,
    offsets: list[float],
    objective: str,
    priors: list[float],
    primary_prior: float,
) -> tuple[tuple[float, ...], dict[str, Any]]:
    y_true = train["y_true"].to_numpy(dtype=int)
    prob = train["blend_y_prob"].to_numpy(dtype=float)
    base_threshold = float(train["prior_aware_threshold"].mode().iloc[0])
    ids = bin_ids(train[feature].to_numpy(dtype=float), edges)
    n_bins = len(edges) + 1

    best_offsets: tuple[float, ...] | None = None
    best_metrics: dict[str, Any] | None = None
    best_score = -np.inf
    for combo in offsets_product(offsets, n_bins):
        shifted = np.clip(base_threshold + np.asarray(combo, dtype=float)[ids], 0.0, 1.0)
        y_pred = (prob >= shifted).astype(int)
        metrics = fixed_prediction_metrics(y_true, y_pred, priors)
        score = objective_score(metrics, objective, primary_prior)
        if score > best_score:
            best_score = score
            best_offsets = combo
            best_metrics = metrics

    if best_offsets is None or best_metrics is None:
        raise ValueError("No offset candidate was evaluated.")
    best_metrics = dict(best_metrics)
    best_metrics["objective_score"] = float(best_score)
    return best_offsets, best_metrics


def apply_offsets(df: pd.DataFrame, feature: str, edges: np.ndarray, offsets: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    prob = df["blend_y_prob"].to_numpy(dtype=float)
    base_threshold = float(df["prior_aware_threshold"].mode().iloc[0])
    ids = bin_ids(df[feature].to_numpy(dtype=float), edges)
    shifted = np.clip(base_threshold + np.asarray(offsets, dtype=float)[ids], 0.0, 1.0)
    return shifted, (prob >= shifted).astype(int)


def run_candidate(
    panel_df: pd.DataFrame,
    feature: str,
    edge_name: str,
    objective: str,
    offsets: list[float],
    quantiles: list[float],
    priors: list[float],
    primary_prior: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = panel_df[KEY_COLS + ["blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred"]].copy()
    out["conditional_threshold"] = np.nan
    out["conditional_y_pred"] = np.nan
    fold_rows: list[dict[str, Any]] = []

    for fold in sorted(panel_df["fold"].unique()):
        train = panel_df[~panel_df["fold"].eq(fold)].copy()
        valid = panel_df[panel_df["fold"].eq(fold)].copy()
        edge_specs = dict(candidate_edges(train[feature].to_numpy(dtype=float), quantiles))
        if edge_name not in edge_specs:
            raise ValueError(f"Missing edge spec {edge_name} for feature {feature}.")
        edges = edge_specs[edge_name]
        selected_offsets, train_metrics = select_offsets(
            train,
            feature,
            edges,
            offsets,
            objective,
            priors,
            primary_prior,
        )
        valid_threshold, valid_pred = apply_offsets(valid, feature, edges, selected_offsets)
        out.loc[valid.index, "conditional_threshold"] = valid_threshold
        out.loc[valid.index, "conditional_y_pred"] = valid_pred
        fold_rows.append(
            {
                "fold": int(fold),
                "feature": feature,
                "edge_name": edge_name,
                "edges": json.dumps([float(x) for x in edges]),
                "objective": objective,
                "offsets": json.dumps([float(x) for x in selected_offsets]),
                **{f"train_{key}": value for key, value in train_metrics.items()},
            }
        )

    out["prior_aware_threshold"] = out["conditional_threshold"].astype(float)
    out["prior_aware_y_pred"] = out["conditional_y_pred"].astype(int)
    out["threshold_policy"] = f"foldsafe_conditional_{feature}_{edge_name}_{objective}"
    return out.drop(columns=["conditional_threshold", "conditional_y_pred"]), pd.DataFrame(fold_rows)


def reference_panel_prediction(panel_df: pd.DataFrame) -> pd.DataFrame:
    out = panel_df[KEY_COLS + ["blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred"]].copy()
    out["threshold_policy"] = "reference_current"
    return out


def summarize_candidate(panel: str, candidate: str, pred: pd.DataFrame, priors: list[float]) -> dict[str, Any]:
    summary = summarize_selected(pred, priors)
    row = summary[summary["scope"].eq(panel)].iloc[0].to_dict()
    row["panel"] = panel
    row["candidate"] = candidate
    return row


def choose_panel_candidate(scores: pd.DataFrame, panel: str, primary_prior: float) -> dict[str, Any]:
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    baseline = scores[scores["candidate"].eq(BASELINE_CANDIDATE)].iloc[0]
    non_base = scores[~scores["candidate"].eq(BASELINE_CANDIDATE)].copy()

    if panel == "pah":
        promoted = non_base[
            (non_base[f1_col] >= float(baseline[f1_col]))
            & (non_base[mcc_col] > float(baseline[mcc_col]))
            & (non_base["fn"] <= int(baseline["fn"]) + 1)
        ].copy()
    else:
        promoted = non_base[
            (non_base[f1_col] >= float(baseline[f1_col]) + 0.001)
            & (non_base[mcc_col] >= float(baseline[mcc_col]))
            & (non_base["fn"] <= int(baseline["fn"]) + 20)
        ].copy()

    if promoted.empty:
        selected = baseline
        recommendation = "keep_reference"
    else:
        promoted["selection_score"] = (
            promoted[f1_col]
            + 0.20 * promoted[mcc_col]
            + 0.04 * promoted["specificity"]
            - 0.0004 * (promoted["fn"] - int(baseline["fn"])).clip(lower=0)
        )
        selected = promoted.sort_values(["selection_score", f1_col, mcc_col], ascending=False).iloc[0]
        recommendation = "promote_conditional_threshold"

    return {
        "panel": panel,
        "recommendation": recommendation,
        "selected_candidate": str(selected["candidate"]),
        "baseline_f1_prior_80": float(baseline[f1_col]),
        "baseline_mcc_prior_80": float(baseline[mcc_col]),
        "baseline_f1": float(baseline["f1"]),
        "baseline_mcc": float(baseline["mcc"]),
        "baseline_specificity": float(baseline["specificity"]),
        "baseline_recall": float(baseline["recall"]),
        "baseline_fp": int(baseline["fp"]),
        "baseline_fn": int(baseline["fn"]),
        "selected_f1_prior_80": float(selected[f1_col]),
        "selected_mcc_prior_80": float(selected[mcc_col]),
        "selected_f1": float(selected["f1"]),
        "selected_mcc": float(selected["mcc"]),
        "selected_specificity": float(selected["specificity"]),
        "selected_recall": float(selected["recall"]),
        "selected_fp": int(selected["fp"]),
        "selected_fn": int(selected["fn"]),
        "f1_prior_80_delta": float(selected[f1_col] - baseline[f1_col]),
        "mcc_prior_80_delta": float(selected[mcc_col] - baseline[mcc_col]),
        "f1_delta": float(selected["f1"] - baseline["f1"]),
        "mcc_delta": float(selected["mcc"] - baseline["mcc"]),
        "specificity_delta": float(selected["specificity"] - baseline["specificity"]),
        "recall_delta": float(selected["recall"] - baseline["recall"]),
        "fp_delta": int(selected["fp"] - baseline["fp"]),
        "fn_delta": int(selected["fn"] - baseline["fn"]),
    }


def build_selected_predictions(
    reference: pd.DataFrame,
    panel_predictions: dict[str, dict[str, pd.DataFrame]],
    decisions: list[dict[str, Any]],
) -> pd.DataFrame:
    out = reference.copy()
    out["conditional_candidate"] = BASELINE_CANDIDATE
    for decision in decisions:
        if decision["recommendation"] == "keep_reference":
            continue
        panel = str(decision["panel"])
        candidate = str(decision["selected_candidate"])
        panel_pred = panel_predictions[panel][candidate].sort_values(KEY_COLS).copy()
        mask = out["dataset"].eq(panel)
        target = out.loc[mask].sort_values(KEY_COLS).copy()
        if not target[KEY_COLS].reset_index(drop=True).equals(panel_pred[KEY_COLS].reset_index(drop=True)):
            raise ValueError(f"Prediction keys are not aligned for {panel}/{candidate}.")
        idx = target.index.to_numpy()
        out.loc[idx, "prior_aware_threshold"] = panel_pred["prior_aware_threshold"].to_numpy(dtype=float)
        out.loc[idx, "prior_aware_y_pred"] = panel_pred["prior_aware_y_pred"].to_numpy(dtype=int)
        out.loc[idx, "threshold_policy"] = panel_pred["threshold_policy"].to_numpy()
        out.loc[idx, "conditional_candidate"] = candidate
    return out


def comparison_to_reference(reference_summary: pd.DataFrame, selected_summary: pd.DataFrame) -> pd.DataFrame:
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
        "tn",
        "tp",
    ]
    merged = reference_summary[["scope", *metric_cols]].merge(
        selected_summary[["scope", *metric_cols]],
        on="scope",
        suffixes=("_reference", "_selected"),
    )
    for col in metric_cols:
        merged[f"{col}_delta"] = merged[f"{col}_selected"] - merged[f"{col}_reference"]
    return merged


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    view = df[columns].copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: f"{x:.6f}")
    return view.to_markdown(index=False)


def write_notes(output_dir: Path, decisions: list[dict[str, Any]], scores: pd.DataFrame, comparison: pd.DataFrame) -> None:
    decision_df = pd.DataFrame(decisions)
    top = (
        scores[~scores["candidate"].eq(BASELINE_CANDIDATE)]
        .sort_values(["panel", "f1_prior_80", "mcc_prior_80"], ascending=[True, False, False])
        .groupby("panel")
        .head(10)
    )
    comp = comparison[comparison["scope"].isin(["macro_equal_panel", "pooled_all_rows", "master", "pah"])]
    lines = [
        f"# Fold-Safe Conditional Threshold Search - {output_dir.name}",
        "",
        "## Decision",
        "",
        markdown_table(
            decision_df,
            [
                "panel",
                "recommendation",
                "selected_candidate",
                "f1_prior_80_delta",
                "mcc_prior_80_delta",
                "specificity_delta",
                "fp_delta",
                "fn_delta",
            ],
        ),
        "",
        "## Top Candidates",
        "",
        markdown_table(
            top,
            ["panel", "candidate", "f1_prior_80", "mcc_prior_80", "f1", "mcc", "specificity", "recall", "fp", "fn"],
        ),
        "",
        "## Combined Delta",
        "",
        markdown_table(
            comp,
            [
                "scope",
                "f1_prior_80_delta",
                "mcc_prior_80_delta",
                "f1_delta",
                "mcc_delta",
                "specificity_delta",
                "fp_delta",
                "fn_delta",
            ],
        ),
        "",
    ]
    (output_dir / "experiment_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    priors = parse_float_list(args.priors)
    if args.primary_prior not in priors:
        priors = sorted(set([*priors, args.primary_prior]))
    offsets = parse_float_list(args.offsets)
    quantiles = parse_float_list(args.quantiles)
    objectives = [item.strip() for item in args.objectives.split(",") if item.strip()]

    frames = load_frames()
    panels = parse_panels(args.panels, sorted(frames))
    reference_run = Path(args.reference_run).resolve()
    reference = load_reference_predictions(reference_run)
    reference_summary = summarize_selected(reference, priors)

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    output_dir = ROOT / "analysis" / f"{safe_slug(args.github_login)}_{timestamp}_conditional_thresholds"
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    panel_predictions: dict[str, dict[str, pd.DataFrame]] = {}
    all_scores: list[dict[str, Any]] = []
    all_fold_rules: list[pd.DataFrame] = []
    decisions: list[dict[str, Any]] = []

    for panel in panels:
        print(f"Searching conditional thresholds: {panel}")
        panel_df = panel_frame(frames, reference, panel)
        valid_features = [col for col in base_profile_columns(panel_df) if col in panel_df.columns]
        features = parse_name_list(args.features, valid_features)
        edge_specs_by_feature = {
            feature: candidate_edges(panel_df[feature].to_numpy(dtype=float), quantiles)
            for feature in features
        }
        edge_specs_by_feature = {feature: specs for feature, specs in edge_specs_by_feature.items() if specs}
        panel_predictions[panel] = {BASELINE_CANDIDATE: reference_panel_prediction(panel_df)}
        all_scores.append(summarize_candidate(panel, BASELINE_CANDIDATE, panel_predictions[panel][BASELINE_CANDIDATE], priors))

        for feature, edge_specs in edge_specs_by_feature.items():
            for edge_name, _ in edge_specs:
                for objective in objectives:
                    candidate = f"{candidate_slug(feature)}__{edge_name}__{objective}"
                    try:
                        pred, fold_rules = run_candidate(
                            panel_df,
                            feature,
                            edge_name,
                            objective,
                            offsets,
                            quantiles,
                            priors,
                            args.primary_prior,
                        )
                    except ValueError as exc:
                        if "Missing edge spec" in str(exc):
                            continue
                        raise
                    pred["candidate"] = candidate
                    panel_predictions[panel][candidate] = pred
                    score = summarize_candidate(panel, candidate, pred, priors)
                    all_scores.append(score)
                    fold_rules.insert(0, "panel", panel)
                    fold_rules.insert(1, "candidate", candidate)
                    all_fold_rules.append(fold_rules)

        panel_scores = pd.DataFrame([row for row in all_scores if row["panel"] == panel])
        decisions.append(choose_panel_candidate(panel_scores, panel, args.primary_prior))

    scores = pd.DataFrame(all_scores)
    selected_predictions = build_selected_predictions(reference, panel_predictions, decisions)
    selected_summary = summarize_selected(selected_predictions, priors)
    comparison = comparison_to_reference(reference_summary, selected_summary)

    scores.to_csv(output_dir / "conditional_candidate_scores.csv", index=False)
    if all_fold_rules:
        pd.concat(all_fold_rules, ignore_index=True).to_csv(output_dir / "conditional_fold_rules.csv", index=False)
    selected_predictions.to_csv(output_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(output_dir / "selected_summary.csv", index=False)
    selected_summary.to_csv(output_dir / "results_summary.csv", index=False)
    comparison.to_csv(output_dir / "comparison_to_reference.csv", index=False)
    pd.DataFrame(decisions).to_csv(output_dir / "panel_decisions.csv", index=False)

    params = {
        "run_type": "foldsafe_conditional_threshold_search",
        "reference_run": str(reference_run.relative_to(ROOT)) if reference_run.is_relative_to(ROOT) else str(reference_run),
        "panels": panels,
        "features": args.features,
        "objectives": objectives,
        "offsets": offsets,
        "quantiles": quantiles,
        "primary_prior": args.primary_prior,
        "priors": priors,
        "decisions": decisions,
    }
    (output_dir / "model_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (output_dir / "conditional_decision_summary.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    write_notes(output_dir, decisions, scores, comparison)

    print(f"Wrote conditional threshold search: {output_dir}")
    print(json.dumps({"output_dir": str(output_dir), "decisions": decisions}, indent=2))


if __name__ == "__main__":
    main()
