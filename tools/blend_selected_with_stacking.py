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
    format_float,
    markdown_table,
    score_candidate,
    summary_rows,
)


DEFAULT_BASE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.00"
DEFAULT_STACKING_RUN = ROOT / "stacking" / "seyitkaangunes_28.05.2026-12.12"
OBJECTIVES = ["best_f1", "f1_05", "best_mcc", "balanced_accuracy_best_f1_threshold"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blend an existing selected ensemble run with stacking OOF probabilities.")
    parser.add_argument("--base-run", default=str(DEFAULT_BASE_RUN))
    parser.add_argument("--stacking-run", default=str(DEFAULT_STACKING_RUN))
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--max-stacking-weight", type=float, default=0.30)
    parser.add_argument("--selection-objective", default="best_f1", choices=OBJECTIVES)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def weight_grid(step: float, max_weight: float) -> list[float]:
    count = int(round(max_weight / step))
    values = [idx * step for idx in range(count + 1)]
    return [round(value, 10) for value in values if value <= max_weight + 1e-12]


def load_aligned(base_run: Path, stacking_run: Path) -> pd.DataFrame:
    base = pd.read_csv(base_run / "selected_blend_predictions.csv")
    stack = pd.read_csv(stacking_run / "cv_predictions.csv")
    base_cols = ["dataset", "fold", "Variant_ID", "y_true", "blend_y_prob"]
    stack_cols = ["dataset", "fold", "Variant_ID", "y_true", "y_prob"]
    merged = base[base_cols].merge(
        stack[stack_cols].rename(columns={"y_prob": "stacking_y_prob"}),
        on=["dataset", "fold", "Variant_ID", "y_true"],
        how="inner",
    )
    if len(merged) != len(base):
        raise ValueError(f"Aligned row count mismatch: base={len(base)} merged={len(merged)}")
    return merged


def evaluate_alpha_grid(aligned: pd.DataFrame, step: float, max_weight: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset, group in aligned.groupby("dataset", sort=True):
        y_true = group["y_true"].to_numpy(dtype=int)
        base_prob = group["blend_y_prob"].to_numpy(dtype=float)
        stack_prob = group["stacking_y_prob"].to_numpy(dtype=float)
        for alpha in weight_grid(step, max_weight):
            y_prob = (1.0 - alpha) * base_prob + alpha * stack_prob
            label = f"base:{1.0 - alpha:.3f}+stacking:{alpha:.3f}"
            row = score_candidate(dataset, label, {"base": 1.0 - alpha, "stacking": alpha}, y_true, y_prob)
            row["stacking_weight"] = alpha
            rows.append(row)
    return pd.DataFrame(rows)


def select_panel_candidates(candidate_df: pd.DataFrame, objective: str) -> pd.DataFrame:
    if objective == "f1_05":
        sort_cols = ["dataset", "f1_05", "best_f1", "mcc_05", "roc_auc"]
    elif objective == "best_mcc":
        sort_cols = ["dataset", "best_mcc", "best_f1", "f1_05", "roc_auc"]
    elif objective == "balanced_accuracy_best_f1_threshold":
        sort_cols = ["dataset", "balanced_accuracy_best_f1_threshold", "best_f1", "best_mcc", "roc_auc"]
    else:
        sort_cols = ["dataset", "best_f1", "mcc_at_best_f1_threshold", "f1_05", "roc_auc"]
    return (
        candidate_df.sort_values(sort_cols, ascending=[True, *([False] * (len(sort_cols) - 1))])
        .groupby("dataset")
        .head(1)
        .copy()
        .reset_index(drop=True)
    )


def selected_predictions(aligned: pd.DataFrame, selected: pd.DataFrame, objective: str) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for _, row in selected.iterrows():
        dataset = row["dataset"]
        weights = ast.literal_eval(row["weights_json"])
        alpha = float(weights["stacking"])
        group = aligned[aligned["dataset"].eq(dataset)].copy()
        group["blend_y_prob"] = (1.0 - alpha) * group["blend_y_prob"] + alpha * group["stacking_y_prob"]
        group["blend"] = row["blend"]
        group["selection_objective"] = objective
        group["best_f1_threshold"] = row["best_f1_threshold"]
        group["best_mcc_threshold"] = row["best_mcc_threshold"]
        group["blend_y_pred_05"] = (group["blend_y_prob"] >= 0.5).astype(int)
        group["blend_y_pred_best_f1"] = (group["blend_y_prob"] >= row["best_f1_threshold"]).astype(int)
        group["blend_y_pred_best_mcc"] = (group["blend_y_prob"] >= row["best_mcc_threshold"]).astype(int)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    base_run = Path(args.base_run).resolve()
    stacking_run = Path(args.stacking_run).resolve()
    aligned = load_aligned(base_run, stacking_run)
    candidate_df = evaluate_alpha_grid(aligned, args.step, args.max_stacking_weight)
    selected = select_panel_candidates(candidate_df, args.selection_objective)
    selected_preds = selected_predictions(aligned, selected, args.selection_objective)
    selected_summary = summary_rows(selected)

    run_dir.mkdir(parents=True)
    candidate_df.to_csv(run_dir / "all_stacking_blend_candidates.csv", index=False)
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False)
    selected_preds.to_csv(run_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False)

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "selected_blend_plus_stacking_alpha_search",
        "base_run": str(base_run.relative_to(ROOT)),
        "stacking_run": str(stacking_run.relative_to(ROOT)),
        "selection_objective": args.selection_objective,
        "alpha_step": args.step,
        "max_stacking_weight": args.max_stacking_weight,
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    panel_cols = [
        "dataset",
        "blend",
        "stacking_weight",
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
        "stacking_weight",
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

    notes = f"""# Selected blend + stacking alpha search - {run_id}

## Amaç
Stacking modeli tek başına weighted blend'den zayıf kaldığı için sadece düşük oranlı diversity kaynağı olarak işe yarayıp yaramadığını test etmek.

Formül: `final_prob = (1 - alpha) * base_blend_prob + alpha * stacking_prob`.

Base run: `{base_run.relative_to(ROOT)}`.
Stacking run: `{stacking_run.relative_to(ROOT)}`.
Alpha aralığı: `0.00` - `{args.max_stacking_weight:.2f}`, adım `{args.step:.2f}`.
Seçim objective: `{args.selection_objective}`.

## Panel Bazlı Seçilen Karışımlar
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Karışım Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## Dosyalar
- `all_stacking_blend_candidates.csv`: tüm alpha adayları.
- `selected_panel_blends.csv`: panel bazlı seçilen alpha değerleri.
- `selected_blend_predictions.csv`: seçilen karışım OOF tahminleri.
- `selected_summary.csv`: macro ve pooled metrikler.
- `model_params.json`: kaynak runlar ve alpha grid.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[panel_cols].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
