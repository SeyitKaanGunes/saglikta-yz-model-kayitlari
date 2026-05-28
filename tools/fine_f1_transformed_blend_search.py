from __future__ import annotations

import argparse
import json
import re
from datetime import datetime

import numpy as np
import pandas as pd

from fine_f1_blend_search import (
    ROOT,
    SOURCES,
    aligned_predictions,
    candidate_weights,
    evaluate_candidates,
    format_float,
    macro_candidate_summary,
    markdown_table,
    selected_predictions,
    select_panel_candidates,
    summary_rows,
)


TRANSFORMS = [
    "rank",
    "rank_sqrt",
    "rank_square",
    "rank_logit_z_sigmoid",
    "minmax",
    "z_sigmoid",
    "logit_z_sigmoid",
]
OBJECTIVES = ["best_f1", "f1_05", "best_mcc", "balanced_accuracy_best_f1_threshold"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-grid blend search after per-panel source score transforms.")
    parser.add_argument("--transform", required=True, choices=TRANSFORMS)
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--step", type=float, default=0.05, help="Simplex grid step for source weights.")
    parser.add_argument("--selection-objective", default="best_f1", choices=OBJECTIVES)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def z_sigmoid(values: np.ndarray) -> np.ndarray:
    std = float(values.std())
    z_values = (values - float(values.mean())) / std if std > 0 else values - float(values.mean())
    return sigmoid(z_values)


def rank_values(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average", pct=True).to_numpy(dtype=float)


def transform_source(values: np.ndarray, transform: str) -> np.ndarray:
    if transform == "rank":
        return rank_values(values)
    if transform == "rank_sqrt":
        ranks = rank_values(values)
        return np.sqrt(ranks)
    if transform == "rank_square":
        ranks = rank_values(values)
        return np.square(ranks)
    if transform == "rank_logit_z_sigmoid":
        ranks = rank_values(values)
        clipped = np.clip(ranks, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped))
        return z_sigmoid(logits)
    if transform == "minmax":
        minimum = float(values.min())
        maximum = float(values.max())
        if maximum <= minimum:
            return np.full_like(values, 0.5, dtype=float)
        return (values - minimum) / (maximum - minimum)
    if transform == "z_sigmoid":
        return z_sigmoid(values)
    if transform == "logit_z_sigmoid":
        clipped = np.clip(values, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped))
        return z_sigmoid(logits)
    raise ValueError(f"Unknown transform: {transform}")


def transform_predictions(predictions: pd.DataFrame, transform: str) -> pd.DataFrame:
    transformed = predictions.copy()
    for _, group in transformed.groupby("dataset", sort=False):
        idx = group.index
        for source in SOURCES:
            transformed.loc[idx, source] = transform_source(group[source].to_numpy(dtype=float), transform)
    return transformed


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    raw_predictions = aligned_predictions()
    predictions = transform_predictions(raw_predictions, args.transform)
    candidate_df = evaluate_candidates(predictions, args.step)
    selected = select_panel_candidates(candidate_df, args.selection_objective)
    selected_preds = selected_predictions(predictions, selected, args.selection_objective)
    macro_df = macro_candidate_summary(candidate_df)
    selected_summary = summary_rows(selected)

    run_dir.mkdir(parents=True)
    candidate_df.to_csv(run_dir / "all_transformed_blend_candidates.csv", index=False)
    macro_df.to_csv(run_dir / "macro_transformed_blend_summary.csv", index=False)
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False)
    selected_preds.to_csv(run_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False)

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "fine_grid_transformed_source_probability_blend_search",
        "transform": args.transform,
        "selection_objective": args.selection_objective,
        "simplex_step": args.step,
        "sources": SOURCES,
        "candidate_count_per_panel": len(candidate_weights(args.step)),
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
    macro_cols = [
        "blend",
        "macro_best_f1",
        "macro_f1_05",
        "macro_best_mcc",
        "macro_mcc_05",
        "macro_balanced_accuracy_best_f1",
        "macro_balanced_accuracy_05",
        "macro_roc_auc",
        "macro_pr_auc",
    ]
    macro_float_cols = [col for col in macro_cols if col != "blend"]

    notes = f"""# Transformed source F1 blend search - {run_id}

## Amaç
Ham base model olasılıkları yerine panel içinde dönüştürülmüş skorları blend ederek calibration farkının F1 üzerindeki etkisini ölçmek.

Transform: `{args.transform}`.
Simplex step: `{args.step:.2f}`.
Seçim objective: `{args.selection_objective}`.

## Panel Bazlı Seçilen Blendler
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Blend Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## En İyi Global Blendler
{markdown_table(format_float(macro_df.head(12)[macro_cols], macro_float_cols))}

## Dosyalar
- `all_transformed_blend_candidates.csv`: tüm panel/ağırlık adayları.
- `macro_transformed_blend_summary.csv`: aynı ağırlık tüm panellerde kullanılırsa macro sıralama.
- `selected_panel_blends.csv`: panel bazlı seçilen transformed blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF skorları ve label kolonları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `model_params.json`: transform ve grid ayarları.

## Not
Bu skorlar transform sonrası probability gibi yorumlanmamalı; threshold taraması için sıralama/skor olarak kullanılıyor.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[panel_cols].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
