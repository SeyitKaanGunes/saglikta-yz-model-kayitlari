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
from fine_f1_transformed_blend_search import rank_values
from refine_fine_f1_blend_search import local_candidates


DEFAULT_BASE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-17.51"
DEFAULT_BASELINE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-17.51"
SELECTION_MODES = ["macro_mcc_constrained", "pooled_mcc_constrained"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine mixed candidates with per-panel rank power transforms.")
    parser.add_argument("--base-run", default=str(DEFAULT_BASE_RUN))
    parser.add_argument("--baseline-run", default=str(DEFAULT_BASELINE_RUN))
    parser.add_argument("--selection-mode", default="macro_mcc_constrained", choices=SELECTION_MODES)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--radius", type=float, default=0.03)
    parser.add_argument("--topn-per-panel", type=int, default=60)
    parser.add_argument("--max-candidates", type=int, default=120_000)
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def gamma_grid(source_transform: str) -> list[float | None]:
    if source_transform == "none":
        return [None]
    if source_transform == "rank_sqrt":
        return [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
    if source_transform == "rank_square":
        return [1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00]
    if source_transform == "rank":
        return [0.80, 0.90, 1.00, 1.10, 1.20]
    return [None]


def transform_dataset(group: pd.DataFrame, gamma: float | None) -> pd.DataFrame:
    if gamma is None:
        return group.copy()
    out = group.copy()
    for source in SOURCES:
        ranks = rank_values(group[source].to_numpy(dtype=float))
        out[source] = np.power(ranks, gamma)
    return out


def load_base_selection(base_run: Path) -> pd.DataFrame:
    selected = pd.read_csv(base_run / "selected_panel_blends.csv")
    if "source_transform" not in selected.columns:
        raise ValueError(f"Base run lacks source_transform column: {base_run}")
    return selected


def evaluate_candidates(base_selection: pd.DataFrame, step: float, radius: float) -> pd.DataFrame:
    raw = aligned_predictions()
    rows: list[dict[str, Any]] = []
    for _, base_row in base_selection.iterrows():
        dataset = str(base_row["dataset"])
        raw_group = raw[raw["dataset"].eq(dataset)].copy()
        base_weights = ast.literal_eval(base_row["weights_json"])
        weight_candidates = local_candidates(base_weights, step, radius)
        for gamma in gamma_grid(str(base_row["source_transform"])):
            group = transform_dataset(raw_group, gamma)
            y_true = group["y_true"].to_numpy(dtype=int)
            source_probs = {source: group[source].to_numpy(dtype=float) for source in SOURCES}
            for label, weights in weight_candidates:
                y_prob = np.zeros(len(group), dtype=float)
                for source, weight in weights.items():
                    y_prob += source_probs[source] * weight
                row = score_candidate(dataset, label, weights, y_true, y_prob)
                row["rank_power_gamma"] = "none" if gamma is None else float(gamma)
                row["base_source_transform"] = str(base_row["source_transform"])
                row["base_blend"] = str(base_row["blend"])
                row["local_candidate_count"] = len(weight_candidates)
                rows.append(row)
    return pd.DataFrame(rows)


def baseline_value(baseline_run: Path, selection_mode: str) -> float:
    summary = pd.read_csv(baseline_run / "selected_summary.csv")
    row = summary[summary["threshold_policy"].eq("best_f1_threshold")].iloc[0]
    return float(row["macro_f1"] if selection_mode == "macro_mcc_constrained" else row["f1"])


def aggregate_counts(combo: tuple[dict[str, Any], ...]) -> dict[str, int]:
    return {name: int(sum(int(row[f"{name}_best_f1_threshold"]) for row in combo)) for name in ["tn", "fp", "fn", "tp"]}


def combo_scores(combo: tuple[dict[str, Any], ...]) -> dict[str, float]:
    counts = aggregate_counts(combo)
    pooled = metrics_from_counts(counts)
    return {
        "macro_f1": float(np.mean([row["f1_best_f1_threshold"] for row in combo])),
        "macro_mcc": float(np.mean([row["mcc_best_f1_threshold"] for row in combo])),
        "pooled_f1": float(pooled["f1"]),
        "pooled_mcc": float(pooled["mcc"]),
    }


def pareto_front(group: pd.DataFrame) -> pd.DataFrame:
    cols = ["f1_best_f1_threshold", "mcc_best_f1_threshold", "tn_best_f1_threshold", "fp_best_f1_threshold", "fn_best_f1_threshold", "tp_best_f1_threshold"]
    deduped = group.drop_duplicates(cols).copy()
    deduped = deduped.sort_values(["f1_best_f1_threshold", "mcc_best_f1_threshold"], ascending=[False, False])
    rows: list[pd.Series] = []
    best_mcc = -math.inf
    for _, row in deduped.iterrows():
        if float(row["mcc_best_f1_threshold"]) > best_mcc + 1e-12:
            rows.append(row)
            best_mcc = float(row["mcc_best_f1_threshold"])
    return pd.DataFrame(rows).reset_index(drop=True)


def select_macro(candidate_df: pd.DataFrame, min_macro_f1: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    fronts: list[pd.DataFrame] = []
    for dataset, group in candidate_df.groupby("dataset", sort=True):
        front = pareto_front(group)
        front["front_size"] = len(front)
        fronts.append(front)

    best: tuple[float, float, float, tuple[dict[str, Any], ...]] | None = None
    for combo in itertools.product(*[front.to_dict("records") for front in fronts]):
        scores = combo_scores(combo)
        if scores["macro_f1"] >= min_macro_f1 - 1e-12:
            key = (scores["macro_mcc"], scores["pooled_mcc"], scores["pooled_f1"])
            if best is None or key > best[:3]:
                best = (key[0], key[1], key[2], combo)
    if best is None:
        raise ValueError(f"No combo satisfies macro F1 >= {min_macro_f1:.12f}")
    summary = pd.DataFrame(
        [
            {
                "dataset": front["dataset"].iloc[0],
                "front_size": int(len(front)),
                "best_front_f1": float(front["f1_best_f1_threshold"].max()),
                "best_front_mcc": float(front["mcc_best_f1_threshold"].max()),
            }
            for front in fronts
        ]
    )
    return pd.DataFrame(list(best[3])).reset_index(drop=True), summary


def select_pooled(candidate_df: pd.DataFrame, min_pooled_f1: float, topn: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    shortlists: list[pd.DataFrame] = []
    rows: list[dict[str, Any]] = []
    metric_cols = ["f1_best_f1_threshold", "mcc_best_f1_threshold", "tn_best_f1_threshold", "fp_best_f1_threshold", "fn_best_f1_threshold", "tp_best_f1_threshold"]
    for dataset, group in candidate_df.groupby("dataset", sort=True):
        deduped = group.drop_duplicates(metric_cols).copy()
        shortlist = pd.concat(
            [
                deduped.sort_values(["f1_best_f1_threshold", "mcc_best_f1_threshold"], ascending=[False, False]).head(topn),
                deduped.sort_values(["mcc_best_f1_threshold", "f1_best_f1_threshold"], ascending=[False, False]).head(topn),
            ]
        ).drop_duplicates(metric_cols)
        shortlists.append(shortlist.reset_index(drop=True))
        rows.append(
            {
                "dataset": dataset,
                "deduped_candidate_count": int(len(deduped)),
                "shortlist_count": int(len(shortlist)),
                "best_shortlist_f1": float(shortlist["f1_best_f1_threshold"].max()),
                "best_shortlist_mcc": float(shortlist["mcc_best_f1_threshold"].max()),
            }
        )

    best: tuple[float, float, float, tuple[dict[str, Any], ...]] | None = None
    for combo in itertools.product(*[shortlist.to_dict("records") for shortlist in shortlists]):
        scores = combo_scores(combo)
        if scores["pooled_f1"] >= min_pooled_f1 - 1e-12:
            key = (scores["pooled_mcc"], scores["macro_mcc"], scores["macro_f1"])
            if best is None or key > best[:3]:
                best = (key[0], key[1], key[2], combo)
    if best is None:
        raise ValueError(f"No combo satisfies pooled F1 >= {min_pooled_f1:.12f}")
    return pd.DataFrame(list(best[3])).reset_index(drop=True), pd.DataFrame(rows)


def selected_predictions(selected: pd.DataFrame) -> pd.DataFrame:
    raw = aligned_predictions()
    parts: list[pd.DataFrame] = []
    for _, row in selected.iterrows():
        dataset = str(row["dataset"])
        gamma_value = row["rank_power_gamma"]
        gamma = None if str(gamma_value) == "none" else float(gamma_value)
        group = transform_dataset(raw[raw["dataset"].eq(dataset)].copy(), gamma)
        weights = ast.literal_eval(row["weights_json"])
        group["blend_y_prob"] = apply_weights(group, weights)
        group["blend"] = row["blend"]
        group["rank_power_gamma"] = row["rank_power_gamma"]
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
    candidate_df = evaluate_candidates(base_selection, args.step, args.radius)
    if args.max_candidates and len(candidate_df) > args.max_candidates:
        raise ValueError(f"Candidate count {len(candidate_df)} exceeds --max-candidates {args.max_candidates}")

    min_f1 = baseline_value(baseline_run, args.selection_mode)
    if args.selection_mode == "macro_mcc_constrained":
        selected, frontier_summary = select_macro(candidate_df, min_f1)
    else:
        selected, frontier_summary = select_pooled(candidate_df, min_f1, args.topn_per_panel)

    preds = selected_predictions(selected)
    selected_summary = summary_rows(selected)

    run_dir.mkdir(parents=True)
    candidate_df.to_csv(run_dir / "all_rank_power_candidates.csv", index=False, float_format="%.17g")
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False, float_format="%.17g")
    preds.to_csv(run_dir / "selected_blend_predictions.csv", index=False, float_format="%.17g")
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False, float_format="%.17g")
    frontier_summary.to_csv(run_dir / "frontier_summary.csv", index=False, float_format="%.17g")

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "rank_power_mixed_candidate_refinement",
        "base_run": str(base_run.relative_to(ROOT)),
        "baseline_run": str(baseline_run.relative_to(ROOT)),
        "selection_mode": args.selection_mode,
        "min_f1_constraint": min_f1,
        "local_step": args.step,
        "local_radius": args.radius,
        "candidate_count": int(len(candidate_df)),
        "gamma_policy": {
            "rank_sqrt": gamma_grid("rank_sqrt"),
            "rank_square": gamma_grid("rank_square"),
            "rank": gamma_grid("rank"),
        },
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    panel_cols = [
        "dataset",
        "base_source_transform",
        "rank_power_gamma",
        "blend",
        "f1_best_f1_threshold",
        "mcc_best_f1_threshold",
        "balanced_accuracy_best_f1_threshold",
        "tn_best_f1_threshold",
        "fp_best_f1_threshold",
        "fn_best_f1_threshold",
        "tp_best_f1_threshold",
    ]
    panel_float_cols = ["f1_best_f1_threshold", "mcc_best_f1_threshold", "balanced_accuracy_best_f1_threshold"]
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
    notes = f"""# Rank power mixed refinement - {run_id}

## Amaç
17.51 çizgisinde kullanılan `rank_sqrt` ve `rank_square` dönüşümlerini sabit kabul etmek yerine `rank^gamma` olarak ince ayarlamak.

Base run: `{base_run.relative_to(ROOT)}`.
Baseline F1 constraint: `{baseline_run.relative_to(ROOT)}`.
Selection mode: `{args.selection_mode}`.
Minimum F1 constraint: `{min_f1:.12f}`.
Step/radius: `{args.step}` / `{args.radius}`.

## Seçilen Panel Adayları
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Kombinasyon Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## Frontier/Shortlist Özeti
{markdown_table(format_float(frontier_summary, [col for col in frontier_summary.columns if col.startswith("best_")]))}

## Dosyalar
- `all_rank_power_candidates.csv`: gamma ve ağırlık lokal arama adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: seçilen adayların OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: gamma grid ve kısıtlar.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[panel_cols].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
