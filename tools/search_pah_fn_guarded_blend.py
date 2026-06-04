from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optimize_prior_shift_thresholds import (
    ROOT,
    comparison_to_source,
    evaluate_thresholds,
    summarize_selected,
)
from search_pah_benign_aware_blend import (
    LOCKED_PANELS,
    TARGET_PANEL,
    apply_weights,
    collect_sources,
    load_source_predictions,
    safe_slug,
)


DEFAULT_SOURCE_RUN = ROOT / "ensemble" / "alperen_03.06.2026-21.35"
DEFAULT_REFERENCE_RUN = ROOT / "ensemble" / "alperen_03.06.2026-22.45"
KEY_COLS = ["dataset", "fold", "Variant_ID", "y_true"]
SOURCE_COLS = {"dataset", "fold", "Variant_ID", "y_true"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search PAH-only blends with strict FN guardrails while locking other panels."
    )
    parser.add_argument("--source-run", default=str(DEFAULT_SOURCE_RUN))
    parser.add_argument("--reference-run", default=str(DEFAULT_REFERENCE_RUN))
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--primary-prior", type=float, default=0.80)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument("--primary-fn-allowance", type=int, default=1)
    parser.add_argument("--secondary-fn-allowance", type=int, default=2)
    parser.add_argument("--max-observed-f1-drop", type=float, default=0.005)
    parser.add_argument("--max-f1-prior80-drop", type=float, default=0.005)
    parser.add_argument("--fn-delta-penalty", type=float, default=0.015)
    parser.add_argument(
        "--source-weight-grid",
        default="0.01,0.02,0.03,0.05,0.075,0.10",
        help="Weights assigned to the non-current PAH source in current/source pair blends.",
    )
    return parser.parse_args()


def probability_hash(values: np.ndarray) -> str:
    rounded = np.round(values.astype(float), 12)
    return hashlib.sha1(rounded.tobytes()).hexdigest()


def pct_rank(values: pd.Series) -> np.ndarray:
    return values.rank(method="average", pct=True).to_numpy(dtype=float)


def add_rank_sources(raw_sources: pd.DataFrame) -> pd.DataFrame:
    out = raw_sources.copy()
    for col in [c for c in raw_sources.columns if c not in SOURCE_COLS]:
        out[f"rank_{col}"] = pct_rank(raw_sources[col])
    return out


def candidate_specs(sources: pd.DataFrame, source_weight_grid: list[float]) -> list[dict[str, Any]]:
    source_cols = [col for col in sources.columns if col not in SOURCE_COLS]
    if "current_21_35" not in source_cols:
        raise ValueError("current_21_35 source is missing.")
    if "rank_current_21_35" not in source_cols:
        raise ValueError("rank_current_21_35 source is missing.")

    specs: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(label: str, weights: dict[str, float], transform: str) -> None:
        values = apply_weights(sources, weights)
        h = probability_hash(values)
        if h in seen:
            return
        seen.add(h)
        specs.append(
            {
                "label": label,
                "weights": weights,
                "transform": transform,
                "prob_hash": h,
            }
        )

    add("current_21_35", {"current_21_35": 1.0}, "raw")

    raw_cols = [col for col in source_cols if not col.startswith("rank_")]
    rank_cols = [col for col in source_cols if col.startswith("rank_")]

    for col in raw_cols:
        if col != "current_21_35":
            add(col, {col: 1.0}, "raw")
            for source_weight in source_weight_grid:
                current_weight = 1.0 - source_weight
                add(
                    f"raw_current_21_35:{current_weight:.3f}+{col}:{source_weight:.3f}",
                    {"current_21_35": current_weight, col: source_weight},
                    "raw",
                )

    for col in rank_cols:
        if col != "rank_current_21_35":
            add(col, {col: 1.0}, "rank")
            for source_weight in source_weight_grid:
                current_weight = 1.0 - source_weight
                add(
                    f"rank_current_21_35:{current_weight:.3f}+{col}:{source_weight:.3f}",
                    {"rank_current_21_35": current_weight, col: source_weight},
                    "rank",
                )

    return specs


def score_all_thresholds(
    spec: dict[str, Any],
    sources: pd.DataFrame,
    priors: list[float],
    baseline: pd.Series,
    args: argparse.Namespace,
) -> pd.DataFrame:
    pred = sources[KEY_COLS].copy()
    pred["blend_y_prob"] = apply_weights(sources, spec["weights"])
    pred["selected_threshold"] = float(baseline["threshold"])
    thresholds = evaluate_thresholds(pred, priors)
    thresholds["candidate"] = spec["label"]
    thresholds["transform"] = spec["transform"]
    thresholds["weights_json"] = json.dumps(spec["weights"], sort_keys=True)
    thresholds["prob_hash"] = spec["prob_hash"]
    thresholds["fn_delta"] = thresholds["fn"] - int(baseline["fn"])
    thresholds["fp_delta"] = thresholds["fp"] - int(baseline["fp"])
    thresholds["f1_delta"] = thresholds["f1"] - float(baseline["f1"])
    thresholds["mcc_delta"] = thresholds["mcc"] - float(baseline["mcc"])
    thresholds["specificity_delta"] = thresholds["specificity"] - float(baseline["specificity"])
    thresholds["f1_prior_80_delta"] = thresholds["f1_prior_80"] - float(baseline["f1_prior_80"])
    thresholds["mcc_prior_80_delta"] = thresholds["mcc_prior_80"] - float(baseline["mcc_prior_80"])
    thresholds["cost_score"] = (
        thresholds["f1_prior_80"]
        + 0.25 * thresholds["mcc_prior_80"]
        + 0.10 * thresholds["specificity"]
        - args.fn_delta_penalty * thresholds["fn_delta"].clip(lower=0)
    )
    return thresholds


def tier_mask(df: pd.DataFrame, baseline: pd.Series, args: argparse.Namespace, allowance: int) -> pd.Series:
    max_fn = int(baseline["fn"]) + allowance
    return (
        (df["fn"] <= max_fn)
        & (df["f1_prior_80"] >= float(baseline["f1_prior_80"]))
        & (df["mcc_prior_80"] > float(baseline["mcc_prior_80"]))
        & (df["specificity"] > float(baseline["specificity"]))
        & (df["f1"] >= float(baseline["f1"]) - args.max_observed_f1_drop)
    )


def best_row(df: pd.DataFrame) -> pd.Series:
    return df.sort_values(
        ["cost_score", "f1_prior_80", "mcc_prior_80", "specificity", "f1", "fn", "fp"],
        ascending=[False, False, False, False, False, True, True],
    ).iloc[0]


def choose_candidate_row(group: pd.DataFrame, baseline: pd.Series, args: argparse.Namespace) -> pd.Series:
    primary = group[tier_mask(group, baseline, args, args.primary_fn_allowance)]
    if not primary.empty:
        out = best_row(primary).copy()
        out["selection_tier"] = "primary_fn_guarded"
        return out

    secondary = group[tier_mask(group, baseline, args, args.secondary_fn_allowance)]
    if not secondary.empty:
        out = best_row(secondary).copy()
        out["selection_tier"] = "secondary_alternative"
        return out

    specificity = group[
        (group["specificity"] > float(baseline["specificity"]))
        & (group["f1_prior_80"] >= float(baseline["f1_prior_80"]) - args.max_f1_prior80_drop)
        & (group["f1"] >= float(baseline["f1"]) - args.max_observed_f1_drop)
    ]
    if not specificity.empty:
        out = best_row(specificity).copy()
        out["selection_tier"] = "specificity_heavy"
        return out

    out = best_row(group).copy()
    out["selection_tier"] = "fallback_best_cost"
    return out


def candidate_score_table(frontier: pd.DataFrame, baseline: pd.Series, args: argparse.Namespace) -> pd.DataFrame:
    rows = [choose_candidate_row(group, baseline, args) for _, group in frontier.groupby("candidate", sort=False)]
    out = pd.DataFrame(rows)
    out["is_baseline"] = out["candidate"].eq("current_21_35")
    return out.sort_values(
        ["selection_tier", "cost_score", "f1_prior_80", "mcc_prior_80", "specificity"],
        ascending=[True, False, False, False, False],
    )


def pick_decisions(candidate_scores: pd.DataFrame, baseline: pd.Series) -> dict[str, pd.Series]:
    non_baseline = candidate_scores[~candidate_scores["candidate"].eq("current_21_35")]
    primary = non_baseline[non_baseline["selection_tier"].eq("primary_fn_guarded")]
    secondary = non_baseline[non_baseline["selection_tier"].eq("secondary_alternative")]
    specificity_strict = non_baseline[
        (non_baseline["specificity"] > float(baseline["specificity"]))
        & (non_baseline["f1_prior_80"] >= float(baseline["f1_prior_80"]))
        & (non_baseline["mcc_prior_80"] > float(baseline["mcc_prior_80"]))
    ]
    specificity = non_baseline[non_baseline["selection_tier"].eq("specificity_heavy")]
    baseline_row = candidate_scores[candidate_scores["candidate"].eq("current_21_35")].iloc[0]

    recall_safe = best_row(primary) if not primary.empty else baseline_row
    if not primary.empty:
        final_prior = recall_safe
    elif not secondary.empty:
        final_prior = best_row(secondary)
    else:
        final_prior = recall_safe
    if not specificity_strict.empty:
        specificity_alt = best_row(specificity_strict)
    elif not specificity.empty:
        specificity_alt = best_row(specificity)
    else:
        specificity_alt = final_prior

    return {
        "recall_safe_default": recall_safe,
        "final_prior_candidate": final_prior,
        "specificity_heavy_alternative": specificity_alt,
    }


def recommendation(decisions: dict[str, pd.Series]) -> str:
    default = decisions["recall_safe_default"]
    if str(default["candidate"]) != "current_21_35" and str(default["selection_tier"]) == "primary_fn_guarded":
        return "promote_fn_guarded_pah_candidate"
    alt = decisions["final_prior_candidate"]
    if str(alt["candidate"]) != "current_21_35":
        return "keep_specificity_candidate_as_alternative_only"
    return "keep_21_35_as_default"


def build_final_predictions(base_predictions: pd.DataFrame, sources: pd.DataFrame, selected: pd.Series) -> pd.DataFrame:
    out = base_predictions.copy()
    if str(selected["candidate"]) == "current_21_35":
        return out
    weights = json.loads(selected["weights_json"])
    new_pah_prob = apply_weights(sources, weights)
    pah_index = out[out["dataset"].eq(TARGET_PANEL)].index
    out.loc[pah_index, "blend_y_prob"] = new_pah_prob
    out.loc[pah_index, "prior_aware_threshold"] = float(selected["threshold"])
    out.loc[pah_index, "prior_aware_y_pred"] = (new_pah_prob >= float(selected["threshold"])).astype(int)
    out.loc[pah_index, "threshold_policy"] = "pah_fn_guarded_blend"
    out.loc[pah_index, "weights_json"] = selected["weights_json"]
    return out


def fn_region_summary(frontier: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fn in [1, 2, 3, 4]:
        subset = frontier[frontier["fn"].eq(fn)]
        if subset.empty:
            continue
        row = best_row(subset).to_dict()
        row["fn_region"] = fn
        rows.append(row)
    return pd.DataFrame(rows)


def compact_threshold_frontier(frontier: pd.DataFrame) -> pd.DataFrame:
    rows = []
    focused = frontier[frontier["fn"].between(1, 4)]
    for _, group in focused.groupby(["candidate", "fn"], sort=False):
        rows.append(best_row(group))
    if not rows:
        return focused.copy()
    return pd.DataFrame(rows)


def decision_table(decisions: dict[str, pd.Series], rec: str) -> pd.DataFrame:
    rows = []
    for role, row in decisions.items():
        item = row.to_dict()
        item["decision_role"] = role
        item["recommendation"] = rec
        rows.append(item)
    return pd.DataFrame(rows)


def locked_panel_regression_check(base_predictions: pd.DataFrame, final_predictions: pd.DataFrame) -> None:
    locked_mask = base_predictions["dataset"].isin(LOCKED_PANELS)
    cols = ["blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred"]
    for col in cols:
        left = base_predictions.loc[locked_mask, col].reset_index(drop=True)
        right = final_predictions.loc[locked_mask, col].reset_index(drop=True)
        if not left.equals(right):
            raise AssertionError(f"Locked panel regression failed for column: {col}")


def fmt(value: Any, digits: int = 6) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def write_note(
    output_dir: Path,
    source_run: Path,
    baseline: pd.Series,
    selected_summary: pd.DataFrame,
    comparison: pd.DataFrame,
    decisions: dict[str, pd.Series],
    rec: str,
) -> None:
    macro = selected_summary[selected_summary["scope"].eq("macro_equal_panel")].iloc[0]
    pooled = selected_summary[selected_summary["scope"].eq("pooled_all_rows")].iloc[0]
    pah = selected_summary[selected_summary["scope"].eq(TARGET_PANEL)].iloc[0]
    pah_delta = comparison[comparison["scope"].eq(TARGET_PANEL)].iloc[0]
    macro_delta = comparison[comparison["scope"].eq("macro_equal_panel")].iloc[0]

    lines = [
        f"# PAH FN-guarded benign-aware blend search - {output_dir.name}",
        "",
        "## Decision",
        "",
        f"- Recommendation: `{rec}`",
        f"- Source run: `{source_run.relative_to(ROOT)}`",
        "- Locked panels: `cftr`, `kanser`, `master`",
        "- Target panel: `pah`",
        "",
        "## Decision Candidates",
        "",
        "| Role | Tier | Candidate | Threshold | F1@80 | MCC@80 | Specificity | FP | FN |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for role, row in decisions.items():
        lines.append(
            "| "
            f"{role} | {row['selection_tier']} | `{row['candidate']}` | {fmt(row['threshold'])} | "
            f"{fmt(row['f1_prior_80'])} | {fmt(row['mcc_prior_80'])} | {fmt(row['specificity'])} | "
            f"{fmt(row['fp'], 0)} | {fmt(row['fn'], 0)} |"
        )

    lines.extend(
        [
            "",
            "## PAH Default vs 21.35",
            "",
            "| Metric | 21.35 | Selected default | Delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for col in ["f1", "mcc", "precision", "recall", "specificity", "f1_prior_80", "mcc_prior_80", "fp", "fn"]:
        lines.append(f"| {col} | {fmt(baseline[col])} | {fmt(pah[col])} | {fmt(pah_delta[col + '_delta'])} |")

    lines.extend(
        [
            "",
            "## Overall Selected Default",
            "",
            "| Scope | F1 | MCC | Specificity | F1@80 | MCC@80 | FP | FN |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| Macro | {fmt(macro['f1'])} | {fmt(macro['mcc'])} | {fmt(macro['specificity'])} | {fmt(macro['f1_prior_80'])} | {fmt(macro['mcc_prior_80'])} | {fmt(macro['fp'], 0)} | {fmt(macro['fn'], 0)} |",
            f"| Pooled | {fmt(pooled['f1'])} | {fmt(pooled['mcc'])} | {fmt(pooled['specificity'])} | {fmt(pooled['f1_prior_80'])} | {fmt(pooled['mcc_prior_80'])} | {fmt(pooled['fp'], 0)} | {fmt(pooled['fn'], 0)} |",
            "",
            "## Macro Delta vs 21.35",
            "",
            "| F1 delta | MCC delta | Specificity delta | F1@80 delta | MCC@80 delta | FP delta | FN delta |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            f"| {fmt(macro_delta['f1_delta'])} | {fmt(macro_delta['mcc_delta'])} | {fmt(macro_delta['specificity_delta'])} | {fmt(macro_delta['f1_prior_80_delta'])} | {fmt(macro_delta['mcc_prior_80_delta'])} | {fmt(macro_delta['fp_delta'], 0)} | {fmt(macro_delta['fn_delta'], 0)} |",
            "",
        ]
    )
    (output_dir / "experiment_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_run = Path(args.source_run).resolve()
    reference_run = Path(args.reference_run).resolve()
    priors = [float(item.strip()) for item in args.priors.split(",") if item.strip()]
    if args.primary_prior not in priors:
        priors.append(args.primary_prior)
        priors = sorted(set(priors))
    source_weight_grid = [float(item.strip()) for item in args.source_weight_grid.split(",") if item.strip()]

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    output_dir = ROOT / "ensemble" / f"{safe_slug(args.github_login)}_{timestamp}_pah_fn_guarded"
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    base_predictions = load_source_predictions(source_run)
    source_summary = summarize_selected(base_predictions, priors)
    baseline = source_summary[source_summary["scope"].eq(TARGET_PANEL)].iloc[0]

    raw_sources = collect_sources(base_predictions)
    sources = add_rank_sources(raw_sources)
    specs = candidate_specs(sources, source_weight_grid)

    frontier = pd.concat(
        [score_all_thresholds(spec, sources, priors, baseline, args) for spec in specs],
        ignore_index=True,
    )
    candidate_scores = candidate_score_table(frontier, baseline, args)
    decisions = pick_decisions(candidate_scores, baseline)
    rec = recommendation(decisions)
    selected = decisions["recall_safe_default"]

    final_predictions = build_final_predictions(base_predictions, sources, selected)
    locked_panel_regression_check(base_predictions, final_predictions)
    selected_summary = summarize_selected(final_predictions, priors)
    comparison = comparison_to_source(source_summary, selected_summary)
    compact_frontier = compact_threshold_frontier(frontier)

    compact_frontier.to_csv(output_dir / "pah_threshold_frontier.csv", index=False)
    candidate_scores.to_csv(output_dir / "pah_fn_guarded_candidate_scores.csv", index=False)
    fn_region_summary(frontier).to_csv(output_dir / "pah_fn_region_summary.csv", index=False)
    decision_table(decisions, rec).to_csv(output_dir / "candidate_decisions.csv", index=False)
    final_predictions.to_csv(output_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(output_dir / "selected_summary.csv", index=False)
    selected_summary.to_csv(output_dir / "results_summary.csv", index=False)
    source_summary.to_csv(output_dir / "source_selected_summary.csv", index=False)
    comparison.to_csv(output_dir / "comparison_to_21_35.csv", index=False)

    params = {
        "run_type": "pah_fn_guarded_blend_search",
        "source_run": str(source_run.relative_to(ROOT)),
        "reference_run": str(reference_run.relative_to(ROOT)) if reference_run.exists() else None,
        "locked_panels": LOCKED_PANELS,
        "target_panel": TARGET_PANEL,
        "primary_prior": args.primary_prior,
        "scenario_priors": priors,
        "primary_fn_allowance": args.primary_fn_allowance,
        "secondary_fn_allowance": args.secondary_fn_allowance,
        "max_observed_f1_drop": args.max_observed_f1_drop,
        "max_f1_prior80_drop": args.max_f1_prior80_drop,
        "fn_delta_penalty": args.fn_delta_penalty,
        "source_weight_grid": source_weight_grid,
        "source_count": int(len([col for col in raw_sources.columns if col not in SOURCE_COLS])),
        "candidate_count": int(len(specs)),
        "frontier_row_count": int(len(frontier)),
        "compact_frontier_row_count": int(len(compact_frontier)),
        "recommendation": rec,
        "recall_safe_default": decisions["recall_safe_default"]["candidate"],
        "final_prior_candidate": decisions["final_prior_candidate"]["candidate"],
        "specificity_heavy_alternative": decisions["specificity_heavy_alternative"]["candidate"],
    }
    (output_dir / "model_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    write_note(output_dir, source_run, baseline, selected_summary, comparison, decisions, rec)

    print(f"Wrote PAH FN-guarded run: {output_dir}")
    print(f"Recommendation: {rec}")
    print(decision_table(decisions, rec)[["decision_role", "selection_tier", "candidate", "threshold", "f1_prior_80", "mcc_prior_80", "specificity", "fp", "fn"]].to_string(index=False))


if __name__ == "__main__":
    main()
