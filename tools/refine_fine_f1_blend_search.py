from __future__ import annotations

import argparse
import ast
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
    score_candidate,
    selected_predictions,
    summary_rows,
)


DEFAULT_BASE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-11.29"
OBJECTIVES = ["best_f1", "f1_05", "best_mcc", "balanced_accuracy_best_f1_threshold"]
TRANSFORMS = ["none", "rank", "logit_z_sigmoid"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local refinement around a fine-grid F1 blend run.")
    parser.add_argument("--base-run", default=str(DEFAULT_BASE_RUN), help="Run folder with selected_panel_blends.csv.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--step", type=float, default=0.01, help="Local simplex step.")
    parser.add_argument("--radius", type=float, default=0.10, help="Max absolute movement around each base weight.")
    parser.add_argument("--max-candidates", type=int, default=100_000, help="Abort if total local candidates exceed this value. Use 0 to disable.")
    parser.add_argument("--selection-objective", default="best_f1", choices=OBJECTIVES)
    parser.add_argument("--transform", default="none", choices=TRANSFORMS, help="Optional source score transform before local search.")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def integer_ranges_compositions(ranges: list[range], total: int) -> list[tuple[int, ...]]:
    output: list[tuple[int, ...]] = []

    def walk(index: int, remaining: int, values: list[int]) -> None:
        if index == len(ranges) - 1:
            if remaining in ranges[index]:
                output.append(tuple([*values, remaining]))
            return
        for value in ranges[index]:
            if value > remaining:
                break
            walk(index + 1, remaining - value, [*values, value])

    walk(0, total, [])
    return output


def decimals_for_step(step: float) -> int:
    step_text = f"{step:.10f}".rstrip("0").rstrip(".")
    if "." not in step_text:
        return 2
    return max(2, len(step_text.split(".", 1)[1]))


def local_candidates(base_weights: dict[str, float], step: float, radius: float) -> list[tuple[str, dict[str, float]]]:
    units = int(round(1.0 / step))
    if not math.isclose(units * step, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Step must divide 1.0: {step}")
    radius_units = int(round(radius / step))
    base_units = [int(round(float(base_weights.get(source, 0.0)) * units)) for source in SOURCES]

    # Correct any rounding drift by assigning it to the largest base component.
    drift = units - sum(base_units)
    if drift:
        idx = int(np.argmax(base_units))
        base_units[idx] += drift

    ranges = [
        range(max(0, value - radius_units), min(units, value + radius_units) + 1)
        for value in base_units
    ]
    candidates: list[tuple[str, dict[str, float]]] = []
    seen: set[tuple[int, ...]] = set()
    decimals = decimals_for_step(step)
    for comp in integer_ranges_compositions(ranges, units):
        if comp in seen:
            continue
        weights = {
            source: value / units
            for source, value in zip(SOURCES, comp)
            if value > 0
        }
        label = "+".join(f"{source}:{weight:.{decimals}f}" for source, weight in weights.items())
        candidates.append((label, weights))
        seen.add(comp)
    return candidates


def load_base_weights(base_run: Path) -> dict[str, dict[str, float]]:
    selected = pd.read_csv(base_run / "selected_panel_blends.csv")
    output: dict[str, dict[str, float]] = {}
    for _, row in selected.iterrows():
        output[str(row["dataset"])] = ast.literal_eval(row["weights_json"])
    return output


def evaluate_local(predictions: pd.DataFrame, base_weights: dict[str, dict[str, float]], step: float, radius: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset, group in predictions.groupby("dataset"):
        candidates = local_candidates(base_weights[dataset], step, radius)
        y_true = group["y_true"].to_numpy(dtype=int)
        source_probs = {source: group[source].to_numpy(dtype=float) for source in SOURCES}
        for label, weights in candidates:
            y_prob = np.zeros(len(group), dtype=float)
            for source, weight in weights.items():
                y_prob += source_probs[source] * weight
            row = score_candidate(dataset, label, weights, y_true, y_prob)
            row["local_candidate_count"] = len(candidates)
            rows.append(row)
    return pd.DataFrame(rows)


def candidate_counts(base_weights: dict[str, dict[str, float]], step: float, radius: float) -> dict[str, int]:
    return {
        dataset: len(local_candidates(weights, step, radius))
        for dataset, weights in base_weights.items()
    }


def select_panel_candidates(candidate_df: pd.DataFrame, objective: str) -> pd.DataFrame:
    if objective == "f1_05":
        sort_cols = ["dataset", "f1_05", "best_f1", "mcc_05"]
    elif objective == "best_mcc":
        sort_cols = ["dataset", "best_mcc", "best_f1", "f1_05"]
    elif objective == "balanced_accuracy_best_f1_threshold":
        sort_cols = ["dataset", "balanced_accuracy_best_f1_threshold", "best_f1", "best_mcc"]
    else:
        sort_cols = ["dataset", "best_f1", "mcc_at_best_f1_threshold", "f1_05"]
    return (
        candidate_df.sort_values(sort_cols, ascending=[True, *([False] * (len(sort_cols) - 1))])
        .groupby("dataset")
        .head(1)
        .copy()
        .reset_index(drop=True)
    )


def main() -> None:
    args = parse_args()
    base_run = Path(args.base_run).resolve()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    predictions = aligned_predictions()
    if args.transform != "none":
        from fine_f1_transformed_blend_search import transform_predictions

        predictions = transform_predictions(predictions, args.transform)
    base_weights = load_base_weights(base_run)
    candidate_count_map = candidate_counts(base_weights, args.step, args.radius)
    total_candidate_count = sum(candidate_count_map.values())
    if args.max_candidates and total_candidate_count > args.max_candidates:
        raise ValueError(
            f"Local candidate count {total_candidate_count} exceeds --max-candidates {args.max_candidates}: "
            f"{candidate_count_map}"
        )
    candidate_df = evaluate_local(predictions, base_weights, args.step, args.radius)
    selected = select_panel_candidates(candidate_df, args.selection_objective)
    selected_preds = selected_predictions(predictions, selected, args.selection_objective)
    selected_summary = summary_rows(selected)

    run_dir.mkdir(parents=True)
    candidate_df.to_csv(run_dir / "all_local_refine_candidates.csv", index=False)
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False)
    selected_preds.to_csv(run_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False)

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "local_refine_fine_f1_probability_blend_search",
        "source_run": str(base_run.relative_to(ROOT)),
        "selection_objective": args.selection_objective,
        "transform": args.transform,
        "local_step": args.step,
        "local_radius": args.radius,
        "candidate_counts_by_dataset": candidate_count_map,
        "total_candidate_count": total_candidate_count,
        "max_candidates": args.max_candidates,
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    panel_cols = [
        "dataset",
        "blend",
        "best_f1_threshold",
        "best_f1",
        "f1_05",
        "best_mcc",
        "mcc_05",
        "balanced_accuracy_best_f1_threshold",
        "balanced_accuracy_05",
        "fp_best_f1_threshold",
        "fn_best_f1_threshold",
    ]
    panel_float_cols = [
        "best_f1_threshold",
        "best_f1",
        "f1_05",
        "best_mcc",
        "mcc_05",
        "balanced_accuracy_best_f1_threshold",
        "balanced_accuracy_05",
    ]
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

    notes = f"""# Local refined F1 blend search - {run_id}

## Amaç
`{base_run.relative_to(ROOT)}` run'ında bulunan fine-grid ağırlıkların çevresinde lokal arama yapmak.

Bu koşu yeni model eğitmez; aynı OOF kaynakları kullanılır. Her panelde seçili ağırlıkların `{args.radius:.2f}` çevresinde `{args.step:.2f}` adımlı simplex araması yapılır.

Seçim objective: `{args.selection_objective}`.
Source transform: `{args.transform}`.

## Panel Bazlı Seçilen Blendler
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Blend Özetleri
{markdown_table(format_float(selected_summary, summary_float_cols))}

## Dosyalar
- `all_local_refine_candidates.csv`: lokal arama adayları.
- `selected_panel_blends.csv`: panel bazlı seçilen lokal-refine blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve label kolonları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `model_params.json`: kaynak run, radius, step ve aday sayıları.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[panel_cols].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
