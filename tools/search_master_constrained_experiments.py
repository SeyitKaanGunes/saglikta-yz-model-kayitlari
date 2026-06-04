from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optimize_prior_shift_thresholds import (
    ROOT,
    metric_row,
    prior_col,
    summarize_selected,
    threshold_grid,
)


REFERENCE_RUN = ROOT / "ensemble" / "seyitkaangunes_03.06.2026-22.00"
REFERENCE_CANDIDATE = "reference_22_00"
ABLATION_RUN = ROOT / "analysis" / "alperen_04.06.2026-16.50_preprocessing_ablation"
KEY_COLS = ["dataset", "fold", "Variant_ID", "y_true"]
TARGET_PANEL = "master"
LOCKED_PANELS = ["cftr", "kanser", "pah"]
PRIMARY_PRIOR = 0.80
DEFAULT_PRIORS = [0.70, 0.80, 0.90]

EXTERNAL_RUNS: dict[str, Path] = {
    "alperen_21_35": ROOT / "ensemble" / "alperen_03.06.2026-21.35",
    "alperen_20_40": ROOT / "ensemble" / "alperen_03.06.2026-20.40",
    "alperen_22_45": ROOT / "ensemble" / "alperen_03.06.2026-22.45",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Search MASTER-only constrained source blends, missingness-signal blends, "
            "uncertain-band overlays, and threshold frontiers while keeping other panels locked."
        )
    )
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--reference-run", default=str(REFERENCE_RUN))
    parser.add_argument("--primary-prior", type=float, default=PRIMARY_PRIOR)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument("--pair-weights", default="0.05,0.10,0.15,0.20,0.30,0.40,0.50,0.65,0.80")
    parser.add_argument("--overlay-weights", default="0.25,0.50,0.75,1.00")
    parser.add_argument("--overlay-bands", default="0.35:0.65,0.30:0.70,0.40:0.60")
    parser.add_argument("--max-fn-increase", type=int, default=20)
    parser.add_argument("--max-f1-prior-drop", type=float, default=0.002)
    parser.add_argument("--max-fn-increase-for-promotion", type=int, default=15)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_bands(value: str) -> list[tuple[float, float]]:
    bands: list[tuple[float, float]] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        left, right = item.split(":", maxsplit=1)
        lower = float(left)
        upper = float(right)
        if not 0.0 <= lower < upper <= 1.0:
            raise ValueError(f"Invalid overlay band: {item}")
        bands.append((lower, upper))
    return bands


def prediction_threshold_column(df: pd.DataFrame) -> str:
    for col in ["prior_aware_threshold", "best_mcc_threshold", "best_f1_threshold", "selected_threshold"]:
        if col in df.columns:
            return col
    raise ValueError("Prediction file has no usable threshold column.")


def load_reference_predictions(reference_run: Path) -> pd.DataFrame:
    path = reference_run / "selected_blend_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing reference predictions: {path}")
    df = pd.read_csv(path)
    required = {*KEY_COLS, "blend_y_prob"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    threshold_col = prediction_threshold_column(df)
    out = df.copy()
    out["prior_aware_threshold"] = out[threshold_col].astype(float)
    out["prior_aware_y_pred"] = (out["blend_y_prob"].astype(float) >= out["prior_aware_threshold"]).astype(int)
    out["threshold_policy"] = threshold_col
    return out.sort_values(KEY_COLS).reset_index(drop=True)


def load_run_source(run_path: Path, source_name: str) -> pd.DataFrame:
    path = run_path / "selected_blend_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing source predictions: {path}")
    df = pd.read_csv(path)
    required = {*KEY_COLS, "blend_y_prob"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df[KEY_COLS + ["blend_y_prob"]].rename(columns={"blend_y_prob": source_name})


def load_ablation_sources(ablation_run: Path) -> list[pd.DataFrame]:
    path = ablation_run / "ablation_cv_predictions.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    required = {*KEY_COLS, "variant", "blend_y_prob"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    sources: list[pd.DataFrame] = []
    for variant, group in df.groupby("variant", sort=True):
        if str(variant) == "baseline_21_35":
            continue
        name = f"ablation_{safe_slug(str(variant))}"
        sources.append(group[KEY_COLS + ["blend_y_prob"]].rename(columns={"blend_y_prob": name}))
    return sources


def source_probability_columns(reference: pd.DataFrame) -> list[str]:
    excluded = {
        *KEY_COLS,
        "blend_y_prob",
        "blend",
        "source_transform",
        "best_f1_threshold",
        "best_mcc_threshold",
        "blend_y_pred_05",
        "blend_y_pred_best_f1",
        "blend_y_pred_best_mcc",
        "selected_threshold",
        "threshold_policy",
        "prior_aware_threshold",
        "prior_aware_y_pred",
        "weights_json",
        "blend_y_pred",
    }
    cols: list[str] = []
    for col in reference.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(reference[col]):
            cols.append(col)
    return cols


def build_master_source_table(reference_predictions: pd.DataFrame, ablation_run: Path) -> pd.DataFrame:
    master = reference_predictions[reference_predictions["dataset"].eq(TARGET_PANEL)].copy()
    table = master[KEY_COLS + ["blend_y_prob"]].rename(columns={"blend_y_prob": REFERENCE_CANDIDATE})
    for col in source_probability_columns(master):
        table[col] = master[col].astype(float).to_numpy()

    for source_name, run_path in EXTERNAL_RUNS.items():
        source = load_run_source(run_path, source_name)
        table = table.merge(
            source[source["dataset"].eq(TARGET_PANEL)],
            on=KEY_COLS,
            how="inner",
            validate="one_to_one",
        )

    for source in load_ablation_sources(ablation_run):
        table = table.merge(
            source[source["dataset"].eq(TARGET_PANEL)],
            on=KEY_COLS,
            how="inner",
            validate="one_to_one",
        )

    if len(table) != len(master):
        raise ValueError(f"MASTER source alignment changed row count: {len(master)} -> {len(table)}")
    return table.sort_values(KEY_COLS).reset_index(drop=True)


def apply_uncertain_band_overlay(
    reference: np.ndarray,
    source: np.ndarray,
    *,
    lower: float,
    upper: float,
    weight: float,
) -> np.ndarray:
    out = reference.astype(float).copy()
    mask = (reference >= lower) & (reference <= upper)
    out[mask] = ((1.0 - weight) * reference[mask]) + (weight * source[mask])
    return np.clip(out, 0.0, 1.0)


def rank_normalize(values: np.ndarray) -> np.ndarray:
    series = pd.Series(values)
    return series.rank(method="average", pct=True).to_numpy(dtype=float)


def candidate_probabilities(
    source_table: pd.DataFrame,
    *,
    pair_weights: list[float],
    overlay_weights: list[float],
    overlay_bands: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    reference = source_table[REFERENCE_CANDIDATE].to_numpy(dtype=float)
    source_cols = [col for col in source_table.columns if col not in KEY_COLS]
    non_reference = [col for col in source_cols if col != REFERENCE_CANDIDATE]

    candidates: list[dict[str, Any]] = [
        {
            "candidate": REFERENCE_CANDIDATE,
            "method": "reference",
            "source": REFERENCE_CANDIDATE,
            "prob": reference,
            "description": "Current balanced reference run with MASTER threshold re-evaluated.",
        }
    ]

    for source in non_reference:
        source_prob = source_table[source].to_numpy(dtype=float)
        candidates.append(
            {
                "candidate": f"single__{source}",
                "method": "single_source",
                "source": source,
                "prob": np.clip(source_prob, 0.0, 1.0),
                "description": f"MASTER single source: {source}.",
            }
        )

        for weight in pair_weights:
            blended = ((1.0 - weight) * reference) + (weight * source_prob)
            candidates.append(
                {
                    "candidate": f"pair_ref_{weight:.2f}__{source}",
                    "method": "pair_blend",
                    "source": source,
                    "weight": weight,
                    "prob": np.clip(blended, 0.0, 1.0),
                    "description": f"Reference/source probability blend, source weight {weight:.2f}.",
                }
            )

            rank_blended = ((1.0 - weight) * rank_normalize(reference)) + (weight * rank_normalize(source_prob))
            candidates.append(
                {
                    "candidate": f"rank_pair_ref_{weight:.2f}__{source}",
                    "method": "rank_pair_blend",
                    "source": source,
                    "weight": weight,
                    "prob": np.clip(rank_blended, 0.0, 1.0),
                    "description": f"Rank-normalized reference/source blend, source weight {weight:.2f}.",
                }
            )

        for lower, upper in overlay_bands:
            for weight in overlay_weights:
                overlaid = apply_uncertain_band_overlay(
                    reference,
                    source_prob,
                    lower=lower,
                    upper=upper,
                    weight=weight,
                )
                candidates.append(
                    {
                        "candidate": f"uncertain_{lower:.2f}_{upper:.2f}_{weight:.2f}__{source}",
                        "method": "uncertain_band_overlay",
                        "source": source,
                        "weight": weight,
                        "lower": lower,
                        "upper": upper,
                        "prob": overlaid,
                        "description": f"Use source only in reference probability band {lower:.2f}-{upper:.2f}.",
                    }
                )

    same_shape_cols = [col for col in ["ensemble_missing_meta_18_33", "ensemble_fp_aware_19_37", "catboost_meta_pooled_20_32"] if col in source_cols]
    if len(same_shape_cols) >= 2:
        all_equal = np.mean([source_table[col].to_numpy(dtype=float) for col in same_shape_cols], axis=0)
        candidates.append(
            {
                "candidate": "ablation_equal_meta_sources",
                "method": "source_ablation",
                "source": "+".join(same_shape_cols),
                "prob": np.clip(all_equal, 0.0, 1.0),
                "description": "Equal-weight ablation of available high-level meta sources.",
            }
        )
        for drop in same_shape_cols:
            keep = [col for col in same_shape_cols if col != drop]
            leave_one_out = np.mean([source_table[col].to_numpy(dtype=float) for col in keep], axis=0)
            candidates.append(
                {
                    "candidate": f"ablation_drop__{drop}",
                    "method": "source_ablation",
                    "source": "+".join(keep),
                    "dropped_source": drop,
                    "prob": np.clip(leave_one_out, 0.0, 1.0),
                    "description": f"Leave-one-source-out ablation, dropped {drop}.",
                }
            )

    return candidates


def evaluate_probability_vector(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    priors: list[float],
    *,
    extra_thresholds: list[float] | None = None,
) -> pd.DataFrame:
    rows = [
        metric_row(
            TARGET_PANEL,
            float(threshold),
            y_true,
            y_prob,
            priors,
        )
        for threshold in threshold_grid(y_prob, extra_thresholds=extra_thresholds)
    ]
    return pd.DataFrame(rows)


def selected_rows_for_candidate(
    frontier: pd.DataFrame,
    *,
    primary_prior: float,
    baseline: pd.Series | None,
    max_fn_increase: int,
    max_f1_prior_drop: float,
) -> pd.DataFrame:
    f1_prior = prior_col("f1", primary_prior)
    mcc_prior = prior_col("mcc", primary_prior)
    precision_prior = prior_col("precision", primary_prior)
    pred_pos_prior = prior_col("predicted_positive_rate", primary_prior)

    rows: list[dict[str, Any]] = []

    def pick(strategy: str, frame: pd.DataFrame, sort_cols: list[str], ascending: list[bool]) -> None:
        if frame.empty:
            return
        row = frame.sort_values(sort_cols, ascending=ascending).iloc[0].to_dict()
        row["strategy"] = strategy
        row["expected_f1_primary"] = float(row[f1_prior])
        row["expected_mcc_primary"] = float(row[mcc_prior])
        row["expected_precision_primary"] = float(row[precision_prior])
        row["expected_predicted_positive_rate_primary"] = float(row[pred_pos_prior])
        rows.append(row)

    pick("best_observed_f1", frontier, ["f1", "mcc", "specificity"], [False, False, False])
    pick("best_observed_mcc", frontier, ["mcc", "f1", "specificity"], [False, False, False])
    pick("best_f1_prior_80", frontier, [f1_prior, mcc_prior, "f1", "specificity"], [False, False, False, False])
    pick("best_mcc_prior_80", frontier, [mcc_prior, f1_prior, "mcc", "specificity"], [False, False, False, False])

    best_f1_prior = float(frontier[f1_prior].max())
    guarded = frontier[frontier[f1_prior] >= best_f1_prior - max_f1_prior_drop].copy()
    if baseline is not None:
        guarded = guarded[
            (guarded["fn"] <= int(baseline["fn"]) + max_fn_increase)
            & (guarded["recall"] >= max(0.0, float(baseline["recall"]) - 0.025))
        ].copy()
    if guarded.empty:
        guarded = frontier[frontier[f1_prior] >= best_f1_prior - max_f1_prior_drop].copy()
    if guarded.empty:
        guarded = frontier.copy()
    pick(
        "guarded",
        guarded,
        [mcc_prior, "mcc", "specificity", f1_prior, "recall"],
        [False, False, False, False, False],
    )

    out = pd.DataFrame(rows)
    return out.drop_duplicates(["strategy", "threshold"]).reset_index(drop=True)


def evaluate_candidates(
    source_table: pd.DataFrame,
    candidate_specs: list[dict[str, Any]],
    *,
    priors: list[float],
    primary_prior: float,
    reference_threshold: float,
    max_fn_increase: int,
    max_f1_prior_drop: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y_true = source_table["y_true"].to_numpy(dtype=int)
    rows: list[pd.DataFrame] = []
    reference_frontier: pd.DataFrame | None = None
    baseline_row: pd.Series | None = None
    metadata_rows: list[dict[str, Any]] = []

    for spec in candidate_specs:
        prob = np.asarray(spec["prob"], dtype=float)
        frontier = evaluate_probability_vector(y_true, prob, priors, extra_thresholds=[reference_threshold])
        if spec["candidate"] == REFERENCE_CANDIDATE:
            reference_frontier = frontier.copy()
            baseline_selected = selected_rows_for_candidate(
                frontier,
                primary_prior=primary_prior,
                baseline=None,
                max_fn_increase=max_fn_increase,
                max_f1_prior_drop=max_f1_prior_drop,
            )
            baseline_row = baseline_selected[baseline_selected["strategy"].eq("guarded")].iloc[0]

        selected = selected_rows_for_candidate(
            frontier,
            primary_prior=primary_prior,
            baseline=baseline_row,
            max_fn_increase=max_fn_increase,
            max_f1_prior_drop=max_f1_prior_drop,
        )
        for key, value in spec.items():
            if key == "prob":
                continue
            selected[key] = value
        rows.append(selected)

        metadata_rows.append(
            {
                "candidate": spec["candidate"],
                "method": spec.get("method", ""),
                "source": spec.get("source", ""),
                "weight": spec.get("weight", np.nan),
                "lower": spec.get("lower", np.nan),
                "upper": spec.get("upper", np.nan),
                "description": spec.get("description", ""),
            }
        )

    if reference_frontier is None:
        raise ValueError("Reference candidate was not evaluated.")
    if baseline_row is None:
        raise ValueError("Reference guarded row was not selected.")

    scores = pd.concat(rows, ignore_index=True)
    metadata = pd.DataFrame(metadata_rows)
    return scores, reference_frontier, metadata


def choose_master_decision(
    candidate_scores: pd.DataFrame,
    *,
    baseline_candidate: str = REFERENCE_CANDIDATE,
    max_f1_prior_drop: float = 0.002,
    max_fn_increase_for_promotion: int = 15,
) -> dict[str, Any]:
    guarded = candidate_scores[candidate_scores["strategy"].eq("guarded")].copy()
    if guarded.empty:
        raise ValueError("No guarded candidate rows found.")
    baseline_rows = guarded[guarded["candidate"].eq(baseline_candidate)]
    if baseline_rows.empty:
        raise ValueError(f"Baseline candidate is missing: {baseline_candidate}")
    baseline = baseline_rows.iloc[0]
    non_baseline = guarded[~guarded["candidate"].eq(baseline_candidate)].copy()

    primary = non_baseline[
        (non_baseline["f1_prior_80"] >= float(baseline["f1_prior_80"]) - max_f1_prior_drop)
        & (non_baseline["mcc_prior_80"] > float(baseline["mcc_prior_80"]))
        & (non_baseline["specificity"] > float(baseline["specificity"]))
        & (non_baseline["fn"] <= int(baseline["fn"]) + max_fn_increase_for_promotion)
    ].copy()
    specificity = non_baseline[
        (non_baseline["specificity"] > float(baseline["specificity"]))
        & (non_baseline["fp"] < int(baseline["fp"]))
        & (non_baseline["f1_prior_80"] >= float(baseline["f1_prior_80"]) - 0.005)
    ].copy()
    score_first = non_baseline[
        (non_baseline["f1_prior_80"] > float(baseline["f1_prior_80"]))
        & (non_baseline["mcc_prior_80"] >= float(baseline["mcc_prior_80"]) - 0.005)
    ].copy()

    def sort_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
        return candidates.sort_values(
            ["mcc_prior_80", "f1_prior_80", "specificity", "fn", "fp"],
            ascending=[False, False, False, True, True],
        )

    if not primary.empty:
        selected = sort_candidates(primary).iloc[0]
        recommendation = "promote_master_candidate"
    else:
        selected = baseline
        recommendation = "keep_reference_22_00"

    if not specificity.empty:
        alternative = specificity.sort_values(
            ["specificity", "f1_prior_80", "mcc_prior_80", "fn"],
            ascending=[False, False, False, True],
        ).iloc[0]
        specificity_alt = str(alternative["candidate"])
    else:
        alternative = selected
        specificity_alt = str(selected["candidate"])

    if not score_first.empty:
        score_first_row = score_first.sort_values(
            ["f1_prior_80", "mcc_prior_80", "specificity"],
            ascending=[False, False, False],
        ).iloc[0]
        score_first_candidate = str(score_first_row["candidate"])
    else:
        score_first_row = selected
        score_first_candidate = str(selected["candidate"])

    return {
        "recommendation": recommendation,
        "selected_candidate": str(selected["candidate"]),
        "selected_method": str(selected.get("method", "")),
        "selected_source": str(selected.get("source", "")),
        "specificity_heavy_alternative": specificity_alt,
        "score_first_alternative": score_first_candidate,
        "baseline_f1_prior_80": float(baseline["f1_prior_80"]),
        "baseline_mcc_prior_80": float(baseline["mcc_prior_80"]),
        "baseline_specificity": float(baseline["specificity"]),
        "baseline_fp": int(baseline["fp"]),
        "baseline_fn": int(baseline["fn"]),
        "selected_f1_prior_80": float(selected["f1_prior_80"]),
        "selected_mcc_prior_80": float(selected["mcc_prior_80"]),
        "selected_specificity": float(selected["specificity"]),
        "selected_fp": int(selected["fp"]),
        "selected_fn": int(selected["fn"]),
        "alternative_f1_prior_80": float(alternative["f1_prior_80"]),
        "alternative_mcc_prior_80": float(alternative["mcc_prior_80"]),
        "alternative_specificity": float(alternative["specificity"]),
        "alternative_fp": int(alternative["fp"]),
        "alternative_fn": int(alternative["fn"]),
        "score_first_f1_prior_80": float(score_first_row["f1_prior_80"]),
        "score_first_mcc_prior_80": float(score_first_row["mcc_prior_80"]),
        "score_first_fp": int(score_first_row["fp"]),
        "score_first_fn": int(score_first_row["fn"]),
    }


def build_selected_predictions(
    reference_predictions: pd.DataFrame,
    source_table: pd.DataFrame,
    candidate_scores: pd.DataFrame,
    candidate_specs: list[dict[str, Any]],
    decision: dict[str, Any],
) -> pd.DataFrame:
    selected_name = decision["selected_candidate"]
    selected_score = candidate_scores[
        candidate_scores["candidate"].eq(selected_name) & candidate_scores["strategy"].eq("guarded")
    ].iloc[0]
    spec_by_name = {spec["candidate"]: spec for spec in candidate_specs}
    prob = np.asarray(spec_by_name[selected_name]["prob"], dtype=float)
    threshold = float(selected_score["threshold"])

    out = reference_predictions.copy()
    target_idx = out["dataset"].eq(TARGET_PANEL)
    keys = out.loc[target_idx, KEY_COLS].reset_index(drop=True)
    aligned = source_table[KEY_COLS].reset_index(drop=True)
    if not keys.equals(aligned):
        raise ValueError("MASTER selected prediction keys are not aligned with source table.")
    out.loc[target_idx, "blend_y_prob"] = prob
    out.loc[target_idx, "prior_aware_threshold"] = threshold
    out.loc[target_idx, "prior_aware_y_pred"] = (prob >= threshold).astype(int)
    out.loc[target_idx, "threshold_policy"] = "master_constrained_guarded"
    out.loc[target_idx, "master_candidate"] = selected_name
    out.loc[~target_idx, "master_candidate"] = REFERENCE_CANDIDATE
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
        "predicted_positive_rate_prior_80",
        "fp",
        "fn",
        "tn",
        "tp",
    ]
    base = reference_summary[["scope", *metric_cols]].copy()
    selected = selected_summary[["scope", *metric_cols]].copy()
    merged = base.merge(selected, on="scope", suffixes=("_reference", "_selected"))
    for col in metric_cols:
        merged[f"{col}_delta"] = merged[f"{col}_selected"] - merged[f"{col}_reference"]
    return merged


def write_notes(
    output_dir: Path,
    decision: dict[str, Any],
    candidate_scores: pd.DataFrame,
    comparison: pd.DataFrame,
    selected_summary: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    guarded = candidate_scores[candidate_scores["strategy"].eq("guarded")].copy()
    top_cols = [
        "candidate",
        "method",
        "source",
        "f1_prior_80",
        "mcc_prior_80",
        "specificity",
        "recall",
        "fp",
        "fn",
        "threshold",
    ]
    top = guarded.sort_values(["mcc_prior_80", "f1_prior_80", "specificity"], ascending=[False, False, False]).head(12)
    master_delta = comparison[comparison["scope"].eq(TARGET_PANEL)].iloc[0]
    selected_master = selected_summary[selected_summary["scope"].eq(TARGET_PANEL)].iloc[0]

    def fmt(value: Any, digits: int = 6) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.{digits}f}"
        return str(value)

    table = top[top_cols].copy()
    for col in table.columns:
        if pd.api.types.is_float_dtype(table[col]):
            table[col] = table[col].map(lambda x: f"{x:.6f}")

    lines = [
        f"# MASTER constrained experiment - {output_dir.name}",
        "",
        "## Scope",
        "",
        f"- Reference run: `{Path(args.reference_run).resolve().relative_to(ROOT)}`",
        f"- Locked panels: `{', '.join(LOCKED_PANELS)}`",
        f"- Target panel: `{TARGET_PANEL}`",
        f"- Primary simulated positive prior: `{args.primary_prior:.2f}`",
        "- Tried methods: threshold frontier, single source, constrained source blend, rank blend, uncertain-band overlay, source ablation, preprocessing-ablation OOF sources.",
        "",
        "## Decision",
        "",
        f"- Recommendation: `{decision['recommendation']}`",
        f"- Selected candidate: `{decision['selected_candidate']}`",
        f"- Specificity-heavy alternative: `{decision['specificity_heavy_alternative']}`",
        f"- Score-first alternative: `{decision['score_first_alternative']}`",
        (
            f"- Reference MASTER F1@80/MCC@80/spec/FP/FN: "
            f"`{fmt(decision['baseline_f1_prior_80'])}/{fmt(decision['baseline_mcc_prior_80'])}/"
            f"{fmt(decision['baseline_specificity'])}/{decision['baseline_fp']}/{decision['baseline_fn']}`"
        ),
        (
            f"- Selected MASTER F1@80/MCC@80/spec/FP/FN: "
            f"`{fmt(decision['selected_f1_prior_80'])}/{fmt(decision['selected_mcc_prior_80'])}/"
            f"{fmt(decision['selected_specificity'])}/{decision['selected_fp']}/{decision['selected_fn']}`"
        ),
        "",
        "## Selected MASTER Row",
        "",
        (
            f"- F1: `{fmt(selected_master['f1'])}`; MCC: `{fmt(selected_master['mcc'])}`; "
            f"recall: `{fmt(selected_master['recall'])}`; specificity: `{fmt(selected_master['specificity'])}`; "
            f"F1@80: `{fmt(selected_master['f1_prior_80'])}`; MCC@80: `{fmt(selected_master['mcc_prior_80'])}`."
        ),
        (
            f"- Delta vs reference on MASTER: F1@80 `{fmt(master_delta['f1_prior_80_delta'])}`, "
            f"MCC@80 `{fmt(master_delta['mcc_prior_80_delta'])}`, specificity `{fmt(master_delta['specificity_delta'])}`, "
            f"FP `{fmt(master_delta['fp_delta'], 0)}`, FN `{fmt(master_delta['fn_delta'], 0)}`."
        ),
        "",
        "## Top Guarded Candidates",
        "",
        table.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "Default promotion is allowed only when the candidate improves MCC@80 and specificity while preserving F1@80 within the configured tolerance and keeping FN increase bounded.",
        "",
    ]
    (output_dir / "experiment_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    priors = parse_float_list(args.priors)
    if args.primary_prior not in priors:
        priors = sorted(set([*priors, args.primary_prior]))

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}_master_constrained"
    output_dir = ROOT / "ensemble" / run_id
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    reference_run = Path(args.reference_run).resolve()
    reference_predictions = load_reference_predictions(reference_run)
    source_table = build_master_source_table(reference_predictions, ABLATION_RUN)
    reference_threshold = float(reference_predictions[reference_predictions["dataset"].eq(TARGET_PANEL)]["prior_aware_threshold"].mode().iloc[0])

    candidates = candidate_probabilities(
        source_table,
        pair_weights=parse_float_list(args.pair_weights),
        overlay_weights=parse_float_list(args.overlay_weights),
        overlay_bands=parse_bands(args.overlay_bands),
    )
    candidate_scores, reference_frontier, candidate_metadata = evaluate_candidates(
        source_table,
        candidates,
        priors=priors,
        primary_prior=args.primary_prior,
        reference_threshold=reference_threshold,
        max_fn_increase=args.max_fn_increase,
        max_f1_prior_drop=args.max_f1_prior_drop,
    )
    decision = choose_master_decision(
        candidate_scores,
        baseline_candidate=REFERENCE_CANDIDATE,
        max_f1_prior_drop=args.max_f1_prior_drop,
        max_fn_increase_for_promotion=args.max_fn_increase_for_promotion,
    )
    selected_predictions_df = build_selected_predictions(
        reference_predictions,
        source_table,
        candidate_scores,
        candidates,
        decision,
    )
    reference_summary = summarize_selected(reference_predictions, priors)
    selected_summary = summarize_selected(selected_predictions_df, priors)
    comparison = comparison_to_reference(reference_summary, selected_summary)

    candidate_scores.to_csv(output_dir / "master_fn_guarded_candidate_scores.csv", index=False, float_format="%.17g")
    reference_frontier.to_csv(output_dir / "master_threshold_frontier.csv", index=False, float_format="%.17g")
    candidate_metadata.to_csv(output_dir / "master_candidate_manifest.csv", index=False, float_format="%.17g")
    source_table.drop(columns=[]).to_csv(output_dir / "master_source_table.csv", index=False, float_format="%.17g")
    selected_predictions_df.to_csv(output_dir / "selected_blend_predictions.csv", index=False, float_format="%.17g")
    selected_summary.to_csv(output_dir / "selected_summary.csv", index=False, float_format="%.17g")
    comparison.to_csv(output_dir / "comparison_to_reference.csv", index=False, float_format="%.17g")

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "master_constrained_source_blend_and_preprocessing_signal_search",
        "reference_run": str(reference_run.relative_to(ROOT)),
        "ablation_run": str(ABLATION_RUN.relative_to(ROOT)),
        "locked_panels": LOCKED_PANELS,
        "target_panel": TARGET_PANEL,
        "primary_prior": args.primary_prior,
        "priors": priors,
        "candidate_count": len(candidates),
        "decision": decision,
        "pair_weights": parse_float_list(args.pair_weights),
        "overlay_weights": parse_float_list(args.overlay_weights),
        "overlay_bands": parse_bands(args.overlay_bands),
        "max_fn_increase": args.max_fn_increase,
        "max_f1_prior_drop": args.max_f1_prior_drop,
        "max_fn_increase_for_promotion": args.max_fn_increase_for_promotion,
    }
    (output_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    write_notes(output_dir, decision, candidate_scores, comparison, selected_summary, args)

    print(output_dir)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    print(selected_summary[selected_summary["scope"].isin(["macro_equal_panel", "pooled_all_rows", TARGET_PANEL])].to_string(index=False))


if __name__ == "__main__":
    main()
