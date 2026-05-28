from __future__ import annotations

import argparse
import ast
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fine_f1_blend_search import (
    ROOT,
    aligned_predictions,
    format_float,
    markdown_table,
    metrics_from_counts,
    selected_predictions,
    summary_rows,
)


DEFAULT_CANDIDATE_FILES = [
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-11.29" / "all_fine_blend_candidates.csv",
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.01" / "all_local_refine_candidates.csv",
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.05" / "all_local_refine_candidates.csv",
]
THRESHOLD_POLICIES = ["05", "best_f1_threshold", "best_mcc_threshold"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select one blend per panel to maximize pooled/global F1.")
    parser.add_argument("--candidate-files", nargs="+", default=[str(path) for path in DEFAULT_CANDIDATE_FILES])
    parser.add_argument("--threshold-policy", default="best_mcc_threshold", choices=THRESHOLD_POLICIES)
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--write-candidate-pool", action="store_true", help="Write the full candidate pool CSV. Disabled by default because it can be large.")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def load_candidates(paths: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path).resolve()
        df = pd.read_csv(path)
        df["candidate_source"] = str(path.relative_to(ROOT))
        frames.append(df)
    candidates = pd.concat(frames, ignore_index=True)
    return candidates.drop_duplicates(["dataset", "weights_json"], keep="first").reset_index(drop=True)


def objective_values(df: pd.DataFrame, rate: float, suffix: str) -> np.ndarray:
    tp = df[f"tp_{suffix}"].to_numpy(dtype=float)
    fp = df[f"fp_{suffix}"].to_numpy(dtype=float)
    fn = df[f"fn_{suffix}"].to_numpy(dtype=float)
    return (2.0 * tp) - rate * ((2.0 * tp) + fp + fn)


def choose_for_rate(candidates: pd.DataFrame, rate: float, suffix: str) -> pd.DataFrame:
    working = candidates.copy()
    working["_pooled_f1_linear_score"] = objective_values(working, rate, suffix)
    f1_col = f"f1_{suffix}"
    mcc_col = f"mcc_{suffix}"
    sort_cols = ["dataset", "_pooled_f1_linear_score", f1_col, mcc_col]
    return (
        working.sort_values(sort_cols, ascending=[True, False, False, False])
        .groupby("dataset")
        .head(1)
        .drop(columns=["_pooled_f1_linear_score"])
        .reset_index(drop=True)
    )


def pooled_f1_from_selection(selected: pd.DataFrame, suffix: str) -> float:
    tp = float(selected[f"tp_{suffix}"].sum())
    fp = float(selected[f"fp_{suffix}"].sum())
    fn = float(selected[f"fn_{suffix}"].sum())
    denom = (2.0 * tp) + fp + fn
    return (2.0 * tp / denom) if denom else 0.0


def optimize_pooled_f1(candidates: pd.DataFrame, suffix: str) -> tuple[pd.DataFrame, float]:
    low = 0.0
    high = 1.0
    for _ in range(80):
        mid = (low + high) / 2.0
        selected = choose_for_rate(candidates, mid, suffix)
        total_score = float(objective_values(selected, mid, suffix).sum())
        if total_score >= 0.0:
            low = mid
        else:
            high = mid

    selected = choose_for_rate(candidates, low, suffix)
    return selected, pooled_f1_from_selection(selected, suffix)


def run_summary(selected: pd.DataFrame, suffix: str) -> dict[str, Any]:
    counts = {name: int(selected[f"{name}_{suffix}"].sum()) for name in ["tn", "fp", "fn", "tp"]}
    return {
        "optimized_threshold_policy": suffix,
        **counts,
        **metrics_from_counts(counts),
        "macro_f1": float(selected[f"f1_{suffix}"].mean()),
        "macro_mcc": float(selected[f"mcc_{suffix}"].mean()),
        "macro_balanced_accuracy": float(selected[f"balanced_accuracy_{suffix}"].mean()),
    }


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    candidates = load_candidates(args.candidate_files)
    selected, optimized_pooled_f1 = optimize_pooled_f1(candidates, args.threshold_policy)
    selected = selected.copy()
    selected["selection_objective"] = f"pooled_f1_{args.threshold_policy}"

    predictions = aligned_predictions()
    selected_preds = selected_predictions(predictions, selected, args.threshold_policy)
    selected_summary = summary_rows(selected)
    pooled_summary = pd.DataFrame([run_summary(selected, args.threshold_policy)])

    run_dir.mkdir(parents=True)
    if args.write_candidate_pool:
        candidates.to_csv(run_dir / "candidate_pool.csv", index=False)
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False)
    selected_preds.to_csv(run_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False)
    pooled_summary.to_csv(run_dir / "pooled_f1_optimized_summary.csv", index=False)

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "pooled_f1_panel_selection",
        "threshold_policy": args.threshold_policy,
        "candidate_files": [str(Path(path).resolve().relative_to(ROOT)) for path in args.candidate_files],
        "candidate_count": int(len(candidates)),
        "optimized_pooled_f1": optimized_pooled_f1,
        "wrote_candidate_pool": bool(args.write_candidate_pool),
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    panel_cols = [
        "dataset",
        "candidate_source",
        "blend",
        f"f1_{args.threshold_policy}",
        f"mcc_{args.threshold_policy}",
        f"balanced_accuracy_{args.threshold_policy}",
        f"fp_{args.threshold_policy}",
        f"fn_{args.threshold_policy}",
        f"tp_{args.threshold_policy}",
    ]
    panel_float_cols = [
        f"f1_{args.threshold_policy}",
        f"mcc_{args.threshold_policy}",
        f"balanced_accuracy_{args.threshold_policy}",
    ]
    summary_float_cols = [
        "accuracy",
        "balanced_accuracy",
        "mcc",
        "f1",
        "precision",
        "recall",
        "specificity",
        "macro_f1",
        "macro_mcc",
        "macro_balanced_accuracy",
    ]
    selected_summary_float_cols = [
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

    notes = f"""# Pooled F1 panel selection - {run_id}

## Amaç
Şartnamedeki F1 formülü tek TP/FP/FN toplamı olarak yazıldığı için panel bazlı maksimum F1 yerine global/pooled F1'i doğrudan maksimize eden panel seçimlerini denemek.

Bu koşu yeni model eğitmez. Aday havuzu önceki ensemble OOF blend adaylarından gelir; her veri seti için bir blend seçilir.

Threshold policy: `{args.threshold_policy}`.

## Seçilen Panel Blendleri
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Pooled F1 Optimize Özet
{markdown_table(format_float(pooled_summary, summary_float_cols))}

## Standart Özetler
{markdown_table(format_float(selected_summary, selected_summary_float_cols))}

## Dosyalar
- `selected_panel_blends.csv`: pooled F1 için seçilen panel blendleri.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve label kolonları.
- `selected_summary.csv`: standart macro ve pooled metrikler.
- `pooled_f1_optimized_summary.csv`: optimize edilen threshold policy için global F1 özeti.
- `model_params.json`: aday kaynakları, aday sayısı ve optimizasyon ayarları.

## Not
Bu seçim OOF üzerinde yapıldığı için hidden testte iyimserlik riski taşır; amacı resmi metrik pooled hesaplanıyorsa daha doğru seçim politikası bulmaktır.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[panel_cols].to_string(index=False))
    print(pooled_summary.to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
