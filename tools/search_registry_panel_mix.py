from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optimize_prior_shift_thresholds import (
    ROOT,
    expected_metrics,
    metric_row,
    metrics_from_counts,
    prior_col,
    summarize_selected,
    threshold_grid,
)


PANELS = ["cftr", "kanser", "master", "pah"]
KEY_COLS = ["dataset", "fold", "Variant_ID", "y_true"]
DEFAULT_BASELINE_RUN = ROOT / "ensemble" / "alperen_04.06.2026-20.41_error_region_conditional_combo"
PRIMARY_PRIOR = 0.80


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Discover selected_blend_predictions.csv files across the registry and search "
            "panel-wise source mixes under official-like prior-shift metrics."
        )
    )
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--baseline-run", default=str(DEFAULT_BASELINE_RUN))
    parser.add_argument("--primary-prior", type=float, default=PRIMARY_PRIOR)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument("--topn-per-panel", type=int, default=80)
    parser.add_argument("--min-pooled-f1-drop", type=float, default=0.001)
    parser.add_argument("--min-macro-f1-drop", type=float, default=0.001)
    parser.add_argument("--objectives", default="score_first,balanced,mcc_first")
    parser.add_argument("--include-analysis", action="store_true", help="Also include analysis/* selected_blend_predictions.csv.")
    parser.add_argument("--exclude-pattern", default="")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def prediction_files(include_analysis: bool, exclude_pattern: str) -> list[Path]:
    roots = ["ensemble", "stacking", "catboost", "xgboost", "extratrees", "randomforest"]
    if include_analysis:
        roots.append("analysis")
    files: list[Path] = []
    pattern = re.compile(exclude_pattern) if exclude_pattern else None
    for root_name in roots:
        root = ROOT / root_name
        if not root.exists():
            continue
        for path in root.glob("*/selected_blend_predictions.csv"):
            rel = str(path.relative_to(ROOT)).replace("\\", "/")
            if pattern and pattern.search(rel):
                continue
            files.append(path)
    return sorted(files)


def probability_column(df: pd.DataFrame) -> str | None:
    for col in ["blend_y_prob", "y_prob", "probability", "prediction"]:
        if col in df.columns:
            return col
    return None


def load_prediction_file(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    prob_col = probability_column(df)
    required = {*KEY_COLS}
    if prob_col is None or not required.issubset(df.columns):
        return None
    out = df[KEY_COLS + [prob_col]].copy().rename(columns={prob_col: "blend_y_prob"})
    out["dataset"] = out["dataset"].astype(str).str.lower()
    out = out[out["dataset"].isin(PANELS)].copy()
    if out.empty:
        return None
    out["y_true"] = out["y_true"].astype(int)
    out["blend_y_prob"] = pd.to_numeric(out["blend_y_prob"], errors="coerce").clip(0.0, 1.0)
    if out["blend_y_prob"].isna().any():
        return None
    threshold_cols = [col for col in ["prior_aware_threshold", "selected_threshold", "best_f1_threshold", "best_mcc_threshold"] if col in df.columns]
    if threshold_cols:
        threshold = pd.to_numeric(df.loc[out.index, threshold_cols[0]], errors="coerce")
        out["source_threshold"] = threshold.fillna(0.5).astype(float).to_numpy()
    else:
        out["source_threshold"] = 0.5
    return out.sort_values(KEY_COLS).reset_index(drop=True)


def source_id(path: Path) -> str:
    return str(path.parent.relative_to(ROOT)).replace("\\", "/")


def evaluate_panel_source(
    panel: str,
    source: str,
    df: pd.DataFrame,
    priors: list[float],
    primary_prior: float,
) -> pd.DataFrame:
    group = df[df["dataset"].eq(panel)].copy()
    if group.empty:
        return pd.DataFrame()
    y_true = group["y_true"].to_numpy(dtype=int)
    y_prob = group["blend_y_prob"].to_numpy(dtype=float)
    extra = group["source_threshold"].dropna().astype(float).unique().tolist()
    frontier = pd.DataFrame(
        [
            metric_row(panel, float(th), y_true, y_prob, priors)
            for th in threshold_grid(y_prob, extra_thresholds=extra)
        ]
    )
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    precision_col = prior_col("precision", primary_prior)

    rows: list[pd.Series] = []
    best_f1 = frontier.sort_values([f1_col, mcc_col, "f1", "specificity"], ascending=False).iloc[0].copy()
    best_f1["strategy"] = "best_f1_prior"
    rows.append(best_f1)

    best_mcc = frontier.sort_values([mcc_col, f1_col, "specificity", "f1"], ascending=False).iloc[0].copy()
    best_mcc["strategy"] = "best_mcc_prior"
    rows.append(best_mcc)

    guarded = frontier[
        (frontier[f1_col] >= float(best_f1[f1_col]) - 0.002)
        & (frontier["f1"] >= float(frontier["f1"].max()) - 0.005)
        & (frontier["recall"] >= max(0.0, float(best_f1["recall"]) - 0.035))
    ].copy()
    if guarded.empty:
        guarded = frontier[frontier[f1_col] >= float(best_f1[f1_col]) - 0.002].copy()
    if guarded.empty:
        guarded = frontier.copy()
    balanced = guarded.sort_values([mcc_col, f1_col, "specificity", precision_col], ascending=False).iloc[0].copy()
    balanced["strategy"] = "balanced_guarded"
    rows.append(balanced)

    out = pd.DataFrame(rows).drop_duplicates(["threshold", "strategy"]).reset_index(drop=True)
    out.insert(0, "source", source)
    out.insert(1, "panel", panel)
    return out


def discover_scores(files: list[Path], priors: list[float], primary_prior: float) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    frames: dict[str, pd.DataFrame] = {}
    rows: list[pd.DataFrame] = []
    for path in files:
        df = load_prediction_file(path)
        if df is None:
            continue
        source = source_id(path)
        present_panels = sorted(set(df["dataset"]) & set(PANELS))
        if not present_panels:
            continue
        frames[source] = df
        for panel in present_panels:
            rows.append(evaluate_panel_source(panel, source, df, priors, primary_prior))
    if not rows:
        raise ValueError("No usable selected prediction files were discovered.")
    scores = pd.concat(rows, ignore_index=True)
    return scores, frames


def counts_from_row(row: dict[str, Any]) -> dict[str, int]:
    return {name: int(row[name]) for name in ["tn", "fp", "fn", "tp"]}


def aggregate_combo(combo: tuple[dict[str, Any], ...], priors: list[float]) -> dict[str, Any]:
    counts = {
        name: int(sum(int(row[name]) for row in combo))
        for name in ["tn", "fp", "fn", "tp"]
    }
    pooled = metrics_from_counts(**{name: float(value) for name, value in counts.items()})
    out: dict[str, Any] = {**counts, **pooled}
    for prior in priors:
        for key, value in expected_metrics(pooled["recall"], pooled["specificity"], prior).items():
            out[prior_col(key, prior)] = value
    for metric in ["f1", "mcc", "balanced_accuracy", "precision", "recall", "specificity"]:
        out[f"macro_{metric}"] = float(np.mean([float(row[metric]) for row in combo]))
    for prior in priors:
        for metric in ["f1", "mcc", "precision", "recall", "specificity"]:
            col = prior_col(metric, prior)
            if col in combo[0]:
                out[f"macro_{col}"] = float(np.mean([float(row[col]) for row in combo]))
    return out


def combo_objective(metrics: dict[str, Any], objective: str, primary_prior: float) -> float:
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    if objective == "score_first":
        return float(metrics[f1_col] + 0.15 * metrics[mcc_col] + 0.015 * metrics["specificity"])
    if objective == "balanced":
        return float(metrics[f1_col] + 0.30 * metrics[mcc_col] + 0.050 * metrics["specificity"])
    if objective == "mcc_first":
        return float(metrics[f1_col] + 0.50 * metrics[mcc_col] + 0.070 * metrics["specificity"])
    raise ValueError(f"Unknown objective: {objective}")


def shortlist_panel(scores: pd.DataFrame, panel: str, topn: int, primary_prior: float) -> pd.DataFrame:
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    panel_scores = scores[scores["panel"].eq(panel)].copy()
    dedupe_cols = ["source", "strategy", "threshold", "tn", "fp", "fn", "tp"]
    panel_scores = panel_scores.drop_duplicates(dedupe_cols)
    parts = [
        panel_scores.sort_values([f1_col, mcc_col, "f1"], ascending=False).head(topn),
        panel_scores.sort_values([mcc_col, f1_col, "specificity"], ascending=False).head(topn),
        panel_scores.sort_values(["f1", "mcc", f1_col], ascending=False).head(topn),
    ]
    shortlist = pd.concat(parts).drop_duplicates(dedupe_cols).reset_index(drop=True)
    shortlist["shortlist_score"] = (
        shortlist[f1_col]
        + 0.25 * shortlist[mcc_col]
        + 0.04 * shortlist["specificity"]
        + 0.04 * shortlist["f1"]
        + 0.02 * shortlist["mcc"]
    )
    return (
        shortlist.sort_values(["shortlist_score", f1_col, mcc_col, "specificity"], ascending=False)
        .head(topn)
        .drop(columns=["shortlist_score"])
        .reset_index(drop=True)
    )


def baseline_metrics(baseline_run: Path, priors: list[float]) -> tuple[pd.DataFrame, dict[str, Any]]:
    pred = load_prediction_file(baseline_run / "selected_blend_predictions.csv")
    if pred is None:
        raise FileNotFoundError(f"Could not load baseline predictions: {baseline_run}")
    pred = pred.rename(columns={"source_threshold": "prior_aware_threshold"})
    pred["prior_aware_y_pred"] = (pred["blend_y_prob"] >= pred["prior_aware_threshold"]).astype(int)
    summary = summarize_selected(pred, priors)
    pooled = summary[summary["scope"].eq("pooled_all_rows")].iloc[0].to_dict()
    macro = summary[summary["scope"].eq("macro_equal_panel")].iloc[0].to_dict()
    metrics = {
        "pooled_f1": float(pooled["f1"]),
        "pooled_f1_prior_80": float(pooled["f1_prior_80"]),
        "pooled_mcc_prior_80": float(pooled["mcc_prior_80"]),
        "macro_f1": float(macro["f1"]),
        "macro_f1_prior_80": float(macro["f1_prior_80"]),
        "macro_mcc_prior_80": float(macro["mcc_prior_80"]),
    }
    return summary, metrics


def select_best_combo(
    scores: pd.DataFrame,
    objective: str,
    baseline: dict[str, Any],
    topn: int,
    priors: list[float],
    primary_prior: float,
    min_pooled_f1_drop: float,
    min_macro_f1_drop: float,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    shortlists = [shortlist_panel(scores, panel, topn, primary_prior) for panel in PANELS]
    shortlist_summary = pd.DataFrame(
        [
            {
                "panel": panel,
                "shortlist_count": int(len(shortlist)),
                "best_f1_prior_80": float(shortlist[prior_col("f1", primary_prior)].max()),
                "best_mcc_prior_80": float(shortlist[prior_col("mcc", primary_prior)].max()),
            }
            for panel, shortlist in zip(PANELS, shortlists)
        ]
    )

    best: tuple[float, dict[str, Any], tuple[dict[str, Any], ...]] | None = None
    min_pooled = float(baseline["pooled_f1_prior_80"]) - min_pooled_f1_drop
    min_macro = float(baseline["macro_f1_prior_80"]) - min_macro_f1_drop
    for combo in itertools.product(*[shortlist.to_dict("records") for shortlist in shortlists]):
        metrics = aggregate_combo(combo, priors)
        if float(metrics[prior_col("f1", primary_prior)]) < min_pooled:
            continue
        if float(metrics[f"macro_{prior_col('f1', primary_prior)}"]) < min_macro:
            continue
        score = combo_objective(metrics, objective, primary_prior)
        if best is None or score > best[0]:
            best = (score, metrics, combo)

    if best is None:
        raise ValueError(f"No combo found for objective={objective}.")
    selected = pd.DataFrame(list(best[2]))
    best[1]["objective_score"] = float(best[0])
    return selected, best[1], shortlist_summary


def selected_predictions(selected: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for _, row in selected.iterrows():
        source = str(row["source"])
        panel = str(row["panel"])
        threshold = float(row["threshold"])
        source_df = frames[source]
        group = source_df[source_df["dataset"].eq(panel)].copy().sort_values(KEY_COLS).reset_index(drop=True)
        group["prior_aware_threshold"] = threshold
        group["prior_aware_y_pred"] = (group["blend_y_prob"] >= threshold).astype(int)
        group["threshold_policy"] = f"registry_mix_{row['strategy']}"
        group["registry_source"] = source
        group["registry_strategy"] = row["strategy"]
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def comparison_to_baseline(baseline_summary: pd.DataFrame, selected_summary: pd.DataFrame) -> pd.DataFrame:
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
    merged = baseline_summary[["scope", *metric_cols]].merge(
        selected_summary[["scope", *metric_cols]],
        on="scope",
        suffixes=("_baseline", "_selected"),
    )
    for col in metric_cols:
        merged[f"{col}_delta"] = merged[f"{col}_selected"] - merged[f"{col}_baseline"]
    return merged


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    view = df[columns].copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: f"{x:.6f}")
    return view.to_markdown(index=False)


def main() -> None:
    args = parse_args()
    priors = parse_float_list(args.priors)
    if args.primary_prior not in priors:
        priors = sorted(set([*priors, args.primary_prior]))
    objectives = [item.strip() for item in args.objectives.split(",") if item.strip()]
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    output_dir = ROOT / "ensemble" / f"{safe_slug(args.github_login)}_{timestamp}_registry_panel_mix"
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    baseline_run = Path(args.baseline_run).resolve()
    baseline_summary, baseline = baseline_metrics(baseline_run, priors)
    files = prediction_files(args.include_analysis, args.exclude_pattern)
    scores, frames = discover_scores(files, priors, args.primary_prior)

    output_dir.mkdir(parents=True)
    scores.to_csv(output_dir / "registry_candidate_scores.csv", index=False)

    objective_rows: list[dict[str, Any]] = []
    best_payload: tuple[str, pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame] | None = None
    for objective in objectives:
        selected, metrics, shortlist_summary = select_best_combo(
            scores,
            objective,
            baseline,
            args.topn_per_panel,
            priors,
            args.primary_prior,
            args.min_pooled_f1_drop,
            args.min_macro_f1_drop,
        )
        pred = selected_predictions(selected, frames)
        summary = summarize_selected(pred, priors)
        comparison = comparison_to_baseline(baseline_summary, summary)
        selected.to_csv(output_dir / f"selected_panel_sources_{objective}.csv", index=False)
        summary.to_csv(output_dir / f"selected_summary_{objective}.csv", index=False)
        comparison.to_csv(output_dir / f"comparison_to_baseline_{objective}.csv", index=False)
        shortlist_summary.to_csv(output_dir / f"shortlist_summary_{objective}.csv", index=False)

        pooled = comparison[comparison["scope"].eq("pooled_all_rows")].iloc[0]
        macro = comparison[comparison["scope"].eq("macro_equal_panel")].iloc[0]
        objective_row = {
            "objective": objective,
            "objective_score": metrics["objective_score"],
            "pooled_f1_prior_80_delta": float(pooled["f1_prior_80_delta"]),
            "pooled_mcc_prior_80_delta": float(pooled["mcc_prior_80_delta"]),
            "macro_f1_prior_80_delta": float(macro["f1_prior_80_delta"]),
            "macro_mcc_prior_80_delta": float(macro["mcc_prior_80_delta"]),
            "fp_delta": int(pooled["fp_delta"]),
            "fn_delta": int(pooled["fn_delta"]),
        }
        objective_rows.append(objective_row)
        key = (
            objective_row["pooled_f1_prior_80_delta"]
            + 0.30 * objective_row["pooled_mcc_prior_80_delta"]
            + 0.20 * objective_row["macro_mcc_prior_80_delta"]
            - 0.0001 * max(0, objective_row["fp_delta"])
        )
        if best_payload is None or key > best_payload[3]["selection_key"]:
            objective_row["selection_key"] = key
            best_payload = (objective, pred, summary, objective_row, comparison)

    if best_payload is None:
        raise ValueError("No objective produced a selected payload.")
    best_objective, best_pred, best_summary, best_metrics, best_comparison = best_payload
    best_pred.to_csv(output_dir / "selected_blend_predictions.csv", index=False)
    best_summary.to_csv(output_dir / "selected_summary.csv", index=False)
    best_summary.to_csv(output_dir / "results_summary.csv", index=False)
    best_comparison.to_csv(output_dir / "comparison_to_baseline.csv", index=False)
    objective_summary = pd.DataFrame(objective_rows)
    objective_summary.to_csv(output_dir / "objective_summary.csv", index=False)

    params = {
        "run_type": "registry_panel_mix_search",
        "baseline_run": str(baseline_run.relative_to(ROOT)) if baseline_run.is_relative_to(ROOT) else str(baseline_run),
        "primary_prior": args.primary_prior,
        "priors": priors,
        "topn_per_panel": args.topn_per_panel,
        "min_pooled_f1_drop": args.min_pooled_f1_drop,
        "min_macro_f1_drop": args.min_macro_f1_drop,
        "include_analysis": bool(args.include_analysis),
        "source_file_count": len(files),
        "usable_source_count": len(frames),
        "candidate_score_count": int(len(scores)),
        "objectives": objectives,
        "selected_objective": best_objective,
        "selected_objective_metrics": best_metrics,
    }
    (output_dir / "model_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    selected_panel_path = output_dir / f"selected_panel_sources_{best_objective}.csv"
    selected_panel = pd.read_csv(selected_panel_path)
    comp_view = best_comparison[best_comparison["scope"].isin(["macro_equal_panel", "pooled_all_rows", *PANELS])]
    notes = [
        f"# Registry Panel Mix Search - {output_dir.name}",
        "",
        f"- Baseline: `{baseline_run.relative_to(ROOT) if baseline_run.is_relative_to(ROOT) else baseline_run}`",
        f"- Selected objective: `{best_objective}`",
        f"- Usable registry sources: `{len(frames)}`",
        f"- Candidate score rows: `{len(scores)}`",
        "",
        "## Objective Summary",
        "",
        markdown_table(objective_summary, ["objective", "pooled_f1_prior_80_delta", "pooled_mcc_prior_80_delta", "macro_f1_prior_80_delta", "macro_mcc_prior_80_delta", "fp_delta", "fn_delta"]),
        "",
        "## Selected Panel Sources",
        "",
        markdown_table(selected_panel, ["panel", "source", "strategy", "threshold", "f1_prior_80", "mcc_prior_80", "f1", "mcc", "specificity", "recall", "fp", "fn"]),
        "",
        "## Delta vs Baseline",
        "",
        markdown_table(comp_view, ["scope", "f1_prior_80_delta", "mcc_prior_80_delta", "f1_delta", "mcc_delta", "specificity_delta", "fp_delta", "fn_delta"]),
        "",
    ]
    (output_dir / "experiment_notes.md").write_text("\n".join(notes), encoding="utf-8")

    print(f"Wrote registry panel mix search: {output_dir}")
    print(objective_summary.to_string(index=False))
    print(comp_view[["scope", "f1_prior_80_delta", "mcc_prior_80_delta", "fp_delta", "fn_delta"]].to_string(index=False))


if __name__ == "__main__":
    main()
