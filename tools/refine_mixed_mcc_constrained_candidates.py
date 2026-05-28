from __future__ import annotations

import argparse
import ast
import itertools
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fine_f1_blend_search import (
    ROOT,
    SOURCES,
    aligned_predictions,
    apply_weights,
    format_float,
    markdown_table,
    metrics_from_counts,
    score_candidate,
    summary_rows,
)
from refine_fine_f1_blend_search import local_candidates
from select_mcc_constrained_mixed_candidates import source_transform


DEFAULT_BASE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-16.33"
DEFAULT_BASELINE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-16.33"
SELECTION_MODES = ["macro_mcc_constrained", "pooled_mcc_constrained"]
THRESHOLD_POLICIES = ["best_f1_threshold", "best_mcc_threshold"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local refine mixed raw/rank/logit candidates under F1 constraints.")
    parser.add_argument("--base-run", default=str(DEFAULT_BASE_RUN), help="Run with selected_panel_blends.csv.")
    parser.add_argument("--baseline-run", default=str(DEFAULT_BASELINE_RUN), help="Run whose F1 must be preserved.")
    parser.add_argument("--selection-mode", default="macro_mcc_constrained", choices=SELECTION_MODES)
    parser.add_argument("--threshold-policy", default="best_f1_threshold", choices=THRESHOLD_POLICIES)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--topn-per-panel", type=int, default=40, help="Used only for pooled mode.")
    parser.add_argument("--max-candidates", type=int, default=120_000)
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def load_base_selection(base_run: Path) -> pd.DataFrame:
    selected = pd.read_csv(base_run / "selected_panel_blends.csv")
    if "source_transform" not in selected.columns:
        selected["source_transform"] = selected.get("candidate_source", "").map(source_transform)
    selected["source_transform"] = selected["source_transform"].fillna("none").replace("", "none")
    return selected


def transformed_prediction_cache(transforms: set[str]) -> dict[str, pd.DataFrame]:
    raw = aligned_predictions()
    cache = {"none": raw}
    if any(transform != "none" for transform in transforms):
        from fine_f1_transformed_blend_search import transform_predictions

        for transform in sorted(transforms):
            if transform != "none":
                cache[transform] = transform_predictions(raw, transform)
    return cache


def evaluate_local_candidates(base_selection: pd.DataFrame, step: float, radius: float) -> pd.DataFrame:
    transforms = set(base_selection["source_transform"].astype(str))
    cache = transformed_prediction_cache(transforms)
    rows: list[dict[str, Any]] = []
    for _, base_row in base_selection.iterrows():
        dataset = str(base_row["dataset"])
        transform = str(base_row["source_transform"])
        weights = ast.literal_eval(base_row["weights_json"])
        candidates = local_candidates(weights, step, radius)
        group = cache[transform][cache[transform]["dataset"].eq(dataset)]
        y_true = group["y_true"].to_numpy(dtype=int)
        source_probs = {source: group[source].to_numpy(dtype=float) for source in SOURCES}
        for label, candidate_weights in candidates:
            y_prob = np.zeros(len(group), dtype=float)
            for source, weight in candidate_weights.items():
                y_prob += source_probs[source] * weight
            row = score_candidate(dataset, label, candidate_weights, y_true, y_prob)
            row["source_transform"] = transform
            row["base_blend"] = base_row["blend"]
            row["local_candidate_count"] = len(candidates)
            rows.append(row)
    return pd.DataFrame(rows)


def baseline_value(baseline_run: Path, threshold_policy: str, selection_mode: str) -> float:
    summary = pd.read_csv(baseline_run / "selected_summary.csv")
    row = summary[summary["threshold_policy"].eq(threshold_policy)].iloc[0]
    if selection_mode == "macro_mcc_constrained":
        return float(row["macro_f1"])
    return float(row["f1"])


def pareto_front(group: pd.DataFrame, suffix: str) -> pd.DataFrame:
    f1_col = f"f1_{suffix}"
    mcc_col = f"mcc_{suffix}"
    count_cols = [f"{name}_{suffix}" for name in ["tn", "fp", "fn", "tp"]]
    deduped = group.drop_duplicates([f1_col, mcc_col, *count_cols]).copy()
    deduped = deduped.sort_values([f1_col, mcc_col], ascending=[False, False])
    rows: list[pd.Series] = []
    best_mcc = -math.inf
    for _, row in deduped.iterrows():
        if float(row[mcc_col]) > best_mcc + 1e-12:
            rows.append(row)
            best_mcc = float(row[mcc_col])
    return pd.DataFrame(rows).reset_index(drop=True)


def aggregate_counts(combo: tuple[dict[str, Any], ...], suffix: str) -> dict[str, int]:
    return {name: int(sum(int(row[f"{name}_{suffix}"]) for row in combo)) for name in ["tn", "fp", "fn", "tp"]}


def combo_metrics(combo: tuple[dict[str, Any], ...], suffix: str) -> dict[str, float]:
    counts = aggregate_counts(combo, suffix)
    pooled = metrics_from_counts(counts)
    return {
        "macro_f1": float(np.mean([row[f"f1_{suffix}"] for row in combo])),
        "macro_mcc": float(np.mean([row[f"mcc_{suffix}"] for row in combo])),
        "pooled_f1": float(pooled["f1"]),
        "pooled_mcc": float(pooled["mcc"]),
    }


def select_macro(candidate_df: pd.DataFrame, suffix: str, min_macro_f1: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    fronts: list[pd.DataFrame] = []
    for dataset, group in candidate_df.groupby("dataset", sort=True):
        front = pareto_front(group, suffix)
        front["front_size"] = len(front)
        fronts.append(front)

    best: tuple[float, float, tuple[dict[str, Any], ...]] | None = None
    for combo in itertools.product(*[front.to_dict("records") for front in fronts]):
        scores = combo_metrics(combo, suffix)
        if scores["macro_f1"] >= min_macro_f1 - 1e-12:
            key = (scores["macro_mcc"], scores["pooled_mcc"], scores["pooled_f1"])
            if best is None or key > best[:3]:
                best = (key[0], key[1], combo)
    if best is None:
        raise ValueError(f"No macro-constrained combo satisfies macro F1 >= {min_macro_f1:.12f}")

    summary = pd.DataFrame(
        [
            {
                "dataset": front["dataset"].iloc[0],
                "front_size": int(len(front)),
                "best_front_f1": float(front[f"f1_{suffix}"].max()),
                "best_front_mcc": float(front[f"mcc_{suffix}"].max()),
            }
            for front in fronts
        ]
    )
    return pd.DataFrame(list(best[2])).reset_index(drop=True), summary


def select_pooled(candidate_df: pd.DataFrame, suffix: str, min_pooled_f1: float, topn: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    shortlists: list[pd.DataFrame] = []
    rows: list[dict[str, Any]] = []
    f1_col = f"f1_{suffix}"
    mcc_col = f"mcc_{suffix}"
    count_cols = [f"{name}_{suffix}" for name in ["tn", "fp", "fn", "tp"]]
    for dataset, group in candidate_df.groupby("dataset", sort=True):
        deduped = group.drop_duplicates([f1_col, mcc_col, *count_cols]).copy()
        shortlist = pd.concat(
            [
                deduped.sort_values([f1_col, mcc_col], ascending=[False, False]).head(topn),
                deduped.sort_values([mcc_col, f1_col], ascending=[False, False]).head(topn),
            ]
        ).drop_duplicates([f1_col, mcc_col, *count_cols])
        shortlists.append(shortlist.reset_index(drop=True))
        rows.append(
            {
                "dataset": dataset,
                "deduped_candidate_count": int(len(deduped)),
                "shortlist_count": int(len(shortlist)),
                "best_shortlist_f1": float(shortlist[f1_col].max()),
                "best_shortlist_mcc": float(shortlist[mcc_col].max()),
            }
        )

    best: tuple[float, float, float, tuple[dict[str, Any], ...]] | None = None
    for combo in itertools.product(*[shortlist.to_dict("records") for shortlist in shortlists]):
        scores = combo_metrics(combo, suffix)
        if scores["pooled_f1"] >= min_pooled_f1 - 1e-12:
            key = (scores["pooled_mcc"], scores["macro_mcc"], scores["macro_f1"])
            if best is None or key > best[:3]:
                best = (key[0], key[1], key[2], combo)
    if best is None:
        raise ValueError(f"No pooled-constrained combo satisfies pooled F1 >= {min_pooled_f1:.12f}")
    return pd.DataFrame(list(best[3])).reset_index(drop=True), pd.DataFrame(rows)


def make_selected_predictions(selected: pd.DataFrame) -> pd.DataFrame:
    transforms = set(selected["source_transform"].astype(str))
    cache = transformed_prediction_cache(transforms)
    parts: list[pd.DataFrame] = []
    for _, row in selected.iterrows():
        dataset = str(row["dataset"])
        transform = str(row["source_transform"])
        group = cache[transform][cache[transform]["dataset"].eq(dataset)].copy()
        weights = ast.literal_eval(row["weights_json"])
        group["blend_y_prob"] = apply_weights(group, weights)
        group["blend"] = row["blend"]
        group["source_transform"] = transform
        group["best_f1_threshold"] = float(row["best_f1_threshold"])
        group["best_mcc_threshold"] = float(row["best_mcc_threshold"])
        group["blend_y_pred_05"] = (group["blend_y_prob"] >= 0.5).astype(int)
        group["blend_y_pred_best_f1"] = (group["blend_y_prob"] >= row["best_f1_threshold"]).astype(int)
        group["blend_y_pred_best_mcc"] = (group["blend_y_prob"] >= row["best_mcc_threshold"]).astype(int)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    args = parse_args()
    base_run = Path(args.base_run).resolve()
    baseline_run = Path(args.baseline_run).resolve()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    base_selection = load_base_selection(base_run)
    candidate_df = evaluate_local_candidates(base_selection, args.step, args.radius)
    total_candidates = int(len(candidate_df))
    if args.max_candidates and total_candidates > args.max_candidates:
        raise ValueError(f"Candidate count {total_candidates} exceeds --max-candidates {args.max_candidates}")

    min_f1 = baseline_value(baseline_run, args.threshold_policy, args.selection_mode)
    if args.selection_mode == "macro_mcc_constrained":
        selected, frontier_summary = select_macro(candidate_df, args.threshold_policy, min_f1)
    else:
        selected, frontier_summary = select_pooled(candidate_df, args.threshold_policy, min_f1, args.topn_per_panel)

    selected_predictions = make_selected_predictions(selected)
    selected_summary = summary_rows(selected)

    run_dir.mkdir(parents=True)
    candidate_df.to_csv(run_dir / "all_local_mixed_candidates.csv", index=False, float_format="%.17g")
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False, float_format="%.17g")
    selected_predictions.to_csv(run_dir / "selected_blend_predictions.csv", index=False, float_format="%.17g")
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False, float_format="%.17g")
    frontier_summary.to_csv(run_dir / "frontier_summary.csv", index=False, float_format="%.17g")

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "local_refine_mixed_mcc_constrained_candidates",
        "base_run": str(base_run.relative_to(ROOT)),
        "baseline_run": str(baseline_run.relative_to(ROOT)),
        "selection_mode": args.selection_mode,
        "threshold_policy": args.threshold_policy,
        "min_f1_constraint": min_f1,
        "local_step": args.step,
        "local_radius": args.radius,
        "total_candidate_count": total_candidates,
        "topn_per_panel": args.topn_per_panel,
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    suffix = args.threshold_policy
    panel_cols = [
        "dataset",
        "source_transform",
        "blend",
        f"f1_{suffix}",
        f"mcc_{suffix}",
        f"balanced_accuracy_{suffix}",
        f"tn_{suffix}",
        f"fp_{suffix}",
        f"fn_{suffix}",
        f"tp_{suffix}",
    ]
    panel_float_cols = [f"f1_{suffix}", f"mcc_{suffix}", f"balanced_accuracy_{suffix}"]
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

    notes = f"""# Local refined mixed MCC-constrained candidates - {run_id}

## Amaç
`{base_run.relative_to(ROOT)}` run'ındaki raw/rank/logit panel seçimlerinin kendi transformlarını koruyarak ağırlık çevresinde lokal arama yapmak.

Selection mode: `{args.selection_mode}`.
Threshold policy: `{args.threshold_policy}`.
F1 constraint baseline: `{baseline_run.relative_to(ROOT)}`.
Minimum F1 constraint: `{min_f1:.12f}`.
Step/radius: `{args.step}` / `{args.radius}`.

## Seçilen Panel Adayları
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Kombinasyon Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## Frontier/Shortlist Özeti
{markdown_table(format_float(frontier_summary, [col for col in frontier_summary.columns if col.startswith("best_")]))}

## Dosyalar
- `all_local_mixed_candidates.csv`: lokal arama adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: kaynak run, kısıt ve local grid.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[panel_cols].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
