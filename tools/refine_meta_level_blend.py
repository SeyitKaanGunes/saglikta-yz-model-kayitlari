from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from blend_meta_level_sources import (
    DEFAULT_SOURCES,
    SELECTION_MODES,
    SOURCE_TRANSFORMS,
    THRESHOLD_POLICIES,
    aligned_predictions,
    baseline_value,
    make_selected_predictions,
    select_macro,
    select_pooled,
    transform_predictions,
    write_notes,
)
from fine_f1_blend_search import ROOT, apply_weights, score_candidate, summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Locally refine a selected meta-level source blend.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument(
        "--anchor-run",
        default=str(ROOT / "ensemble" / "seyitkaangunes_03.06.2026-21.49"),
        help="Run whose selected panel weights define the local search center.",
    )
    parser.add_argument(
        "--baseline-run",
        default=str(ROOT / "ensemble" / "seyitkaangunes_03.06.2026-21.49"),
        help="Run whose selected_summary.csv F1 is preserved.",
    )
    parser.add_argument("--step", type=float, default=0.01, help="Local simplex grid step.")
    parser.add_argument("--radius", type=float, default=0.15, help="Maximum per-source deviation from anchor weight.")
    parser.add_argument("--selection-mode", default="pooled_mcc_constrained", choices=SELECTION_MODES)
    parser.add_argument("--threshold-policy", default="best_mcc_threshold", choices=THRESHOLD_POLICIES)
    parser.add_argument("--topn-per-panel", type=int, default=80, help="Only used for pooled selection.")
    parser.add_argument("--max-candidates", type=int, default=80_000)
    parser.add_argument("--source-transform", default="none", choices=SOURCE_TRANSFORMS)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def integer_compositions(total: int, parts: int) -> list[tuple[int, ...]]:
    if parts == 1:
        return [(total,)]
    output: list[tuple[int, ...]] = []
    for value in range(total + 1):
        for rest in integer_compositions(total - value, parts - 1):
            output.append((value, *rest))
    return output


def local_weight_grid(anchor: dict[str, float], step: float, radius: float) -> list[tuple[str, dict[str, float]]]:
    sources = list(DEFAULT_SOURCES)
    units = int(round(1.0 / step))
    if not math.isclose(units * step, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Step must divide 1.0 closely enough: {step}")

    anchor_units = {source: int(round(float(anchor.get(source, 0.0)) * units)) for source in sources}
    radius_units = int(round(radius * units))

    candidates: list[tuple[str, dict[str, float]]] = []
    seen: set[tuple[int, ...]] = set()
    for comp in integer_compositions(units, len(sources)):
        if comp in seen:
            continue
        if any(abs(value - anchor_units[source]) > radius_units for value, source in zip(comp, sources)):
            continue
        seen.add(comp)
        weights = {source: value / units for source, value in zip(sources, comp) if value > 0}
        label = "+".join(f"{source}:{weight:.2f}" for source, weight in weights.items())
        candidates.append((label, weights))

    if not candidates:
        raise ValueError(f"No local candidates generated for anchor={anchor}, step={step}, radius={radius}")
    return candidates


def load_anchor_weights(anchor_run: Path) -> dict[str, dict[str, float]]:
    selected = pd.read_csv(anchor_run / "selected_panel_blends.csv")
    output: dict[str, dict[str, float]] = {}
    for _, row in selected.iterrows():
        output[str(row["dataset"])] = {key: float(value) for key, value in json.loads(row["weights_json"]).items()}
    return output


def evaluate_local_candidates(
    predictions: pd.DataFrame,
    anchor_weights: dict[str, dict[str, float]],
    step: float,
    radius: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset, group in predictions.groupby("dataset", sort=True):
        if dataset not in anchor_weights:
            raise ValueError(f"Anchor weights are missing dataset: {dataset}")
        candidates = local_weight_grid(anchor_weights[dataset], step, radius)
        y_true = group["y_true"].to_numpy(dtype=int)
        for label, weights in candidates:
            y_prob = apply_weights(group, weights)
            rows.append(score_candidate(dataset, label, weights, y_true, y_prob))
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    anchor_run = Path(args.anchor_run).resolve()
    baseline_run = Path(args.baseline_run).resolve()
    anchor_weights = load_anchor_weights(anchor_run)

    predictions = transform_predictions(aligned_predictions(), args.source_transform)
    candidate_df = evaluate_local_candidates(predictions, anchor_weights, args.step, args.radius)
    candidate_df["source_transform"] = args.source_transform
    total_candidates = int(len(candidate_df))
    if args.max_candidates and total_candidates > args.max_candidates:
        raise ValueError(f"Candidate count {total_candidates} exceeds --max-candidates {args.max_candidates}")

    min_f1 = baseline_value(baseline_run, args.threshold_policy, args.selection_mode)
    if args.selection_mode == "macro_mcc_constrained":
        selected, frontier_summary = select_macro(candidate_df, args.threshold_policy, min_f1)
    else:
        selected, frontier_summary = select_pooled(candidate_df, args.threshold_policy, min_f1, args.topn_per_panel)

    selected_predictions = make_selected_predictions(predictions, selected)
    selected_summary = summary_rows(selected)
    baseline_summary = pd.read_csv(baseline_run / "selected_summary.csv")

    run_dir.mkdir(parents=True)
    candidate_df.to_csv(run_dir / "all_meta_source_blend_candidates.csv", index=False, float_format="%.17g")
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False, float_format="%.17g")
    selected_predictions.to_csv(run_dir / "selected_blend_predictions.csv", index=False, float_format="%.17g")
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False, float_format="%.17g")
    frontier_summary.to_csv(run_dir / "frontier_summary.csv", index=False, float_format="%.17g")

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "meta_level_source_blend_local_refinement",
        "sources": {name: {"family": family, "run_id": run} for name, (family, run) in DEFAULT_SOURCES.items()},
        "anchor_run": str(anchor_run.relative_to(ROOT)),
        "baseline_run": str(baseline_run.relative_to(ROOT)),
        "selection_mode": args.selection_mode,
        "threshold_policy": args.threshold_policy,
        "source_transform": args.source_transform,
        "step": args.step,
        "radius": args.radius,
        "candidate_count": total_candidates,
        "min_f1_constraint": min_f1,
        "topn_per_panel": args.topn_per_panel,
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    write_notes(run_dir, run_id, args, selected, selected_summary, baseline_summary, frontier_summary)

    suffix = args.threshold_policy
    print(run_dir)
    print(selected[["dataset", "blend", f"f1_{suffix}", f"mcc_{suffix}", f"fp_{suffix}", f"fn_{suffix}"]].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
