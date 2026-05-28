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
    summary_rows,
)


DEFAULT_CANDIDATE_FILES = [
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-11.29" / "all_fine_blend_candidates.csv",
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.00" / "all_local_refine_candidates.csv",
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.01" / "all_local_refine_candidates.csv",
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.05" / "all_local_refine_candidates.csv",
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.15" / "all_transformed_blend_candidates.csv",
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.17" / "all_transformed_blend_candidates.csv",
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.20" / "all_local_refine_candidates.csv",
    ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.23" / "all_local_refine_candidates.csv",
]
DEFAULT_BASELINE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-12.20"
THRESHOLD_POLICIES = ["best_f1_threshold", "best_mcc_threshold", "05"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select mixed candidate sources to improve MCC without lowering macro F1.")
    parser.add_argument("--candidate-files", nargs="+", default=[str(path) for path in DEFAULT_CANDIDATE_FILES])
    parser.add_argument("--baseline-run", default=str(DEFAULT_BASELINE_RUN))
    parser.add_argument("--threshold-policy", default="best_f1_threshold", choices=THRESHOLD_POLICIES)
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def load_candidates(paths: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path).resolve()
        frame = pd.read_csv(path)
        frame["candidate_source"] = str(path.relative_to(ROOT))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def source_transform(candidate_source: str) -> str:
    run_dir = (ROOT / candidate_source).parent
    params_path = run_dir / "model_params.json"
    if not params_path.exists():
        return "none"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    return str(params.get("transform", "none"))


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


def baseline_macro_f1(baseline_run: Path, suffix: str) -> float:
    summary = pd.read_csv(baseline_run / "selected_summary.csv")
    return float(summary[summary["threshold_policy"].eq(suffix)]["macro_f1"].iloc[0])


def select_best_combo(candidates: pd.DataFrame, suffix: str, min_macro_f1: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    fronts: list[pd.DataFrame] = []
    for dataset, group in candidates.groupby("dataset", sort=True):
        front = pareto_front(group, suffix)
        front["pareto_front_size"] = len(front)
        fronts.append(front)

    best_combo: tuple[float, float, tuple[dict[str, Any], ...]] | None = None
    for combo in itertools.product(*[front.to_dict("records") for front in fronts]):
        macro_f1 = float(np.mean([row[f"f1_{suffix}"] for row in combo]))
        macro_mcc = float(np.mean([row[f"mcc_{suffix}"] for row in combo]))
        if macro_f1 >= min_macro_f1 - 1e-12:
            if best_combo is None or macro_mcc > best_combo[0] + 1e-12:
                best_combo = (macro_mcc, macro_f1, combo)

    if best_combo is None:
        raise ValueError(f"No candidate combo satisfies macro F1 >= {min_macro_f1:.12f}")

    selected = pd.DataFrame(list(best_combo[2])).reset_index(drop=True)
    front_summary = pd.DataFrame(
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
    return selected, front_summary


def pooled_metrics(selected: pd.DataFrame, suffix: str) -> dict[str, Any]:
    counts = {name: int(selected[f"{name}_{suffix}"].sum()) for name in ["tn", "fp", "fn", "tp"]}
    return {**counts, **metrics_from_counts(counts)}


def transformed_predictions_cache(raw_predictions: pd.DataFrame, transforms: set[str]) -> dict[str, pd.DataFrame]:
    cache = {"none": raw_predictions}
    if any(transform != "none" for transform in transforms):
        from fine_f1_transformed_blend_search import transform_predictions

        for transform in sorted(transforms):
            if transform != "none":
                cache[transform] = transform_predictions(raw_predictions, transform)
    return cache


def make_selected_predictions(selected: pd.DataFrame) -> pd.DataFrame:
    raw_predictions = aligned_predictions()
    selected = selected.copy()
    selected["source_transform"] = selected["candidate_source"].map(source_transform)
    cache = transformed_predictions_cache(raw_predictions, set(selected["source_transform"]))

    parts: list[pd.DataFrame] = []
    for _, row in selected.iterrows():
        dataset = str(row["dataset"])
        transform = str(row["source_transform"])
        predictions = cache[transform]
        group = predictions[predictions["dataset"].eq(dataset)].copy()
        weights = ast.literal_eval(row["weights_json"])
        group["blend_y_prob"] = apply_weights(group, weights)
        group["blend"] = row["blend"]
        group["candidate_source"] = row["candidate_source"]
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
    baseline_run = Path(args.baseline_run).resolve()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    suffix = args.threshold_policy
    candidates = load_candidates(args.candidate_files)
    min_macro_f1 = baseline_macro_f1(baseline_run, suffix)
    selected, front_summary = select_best_combo(candidates, suffix, min_macro_f1)
    selected["source_transform"] = selected["candidate_source"].map(source_transform)
    selected_predictions = make_selected_predictions(selected)
    selected_summary = summary_rows(selected)
    pooled_summary = pd.DataFrame([{f"threshold_policy": suffix, **pooled_metrics(selected, suffix)}])

    run_dir.mkdir(parents=True)
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False)
    selected_predictions.to_csv(run_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False)
    pooled_summary.to_csv(run_dir / "pooled_summary.csv", index=False)
    front_summary.to_csv(run_dir / "pareto_front_summary.csv", index=False)

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "mcc_constrained_mixed_candidate_selection",
        "baseline_run": str(baseline_run.relative_to(ROOT)),
        "threshold_policy": suffix,
        "min_macro_f1": min_macro_f1,
        "candidate_files": [str(Path(path).resolve().relative_to(ROOT)) for path in args.candidate_files],
        "candidate_count": int(len(candidates)),
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    panel_cols = [
        "dataset",
        "source_transform",
        "candidate_source",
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

    notes = f"""# MCC constrained mixed candidate selection - {run_id}

## Amaç
F1'i düşürmeden MCC'yi artırmak için tek bir transform/model ailesine bağlı kalmadan panel bazında en iyi adayları seçmek.

Baseline: `{baseline_run.relative_to(ROOT)}`.
Threshold policy: `{suffix}`.
Şart: `macro F1 >= {min_macro_f1:.12f}`.

## Seçilen Panel Adayları
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Kombinasyon Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## Pareto Front Özeti
{markdown_table(format_float(front_summary, ["best_front_f1", "best_front_mcc"]))}

## Dosyalar
- `selected_panel_blends.csv`: panel bazlı seçilen raw/rank/logit adayları.
- `selected_blend_predictions.csv`: seçilen adayların doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `pooled_summary.csv`: optimize edilen threshold policy için pooled metrik.
- `pareto_front_summary.csv`: panel bazlı Pareto front boyutu.
- `model_params.json`: baseline, aday dosyaları ve F1 kısıtı.

## Not
Bu seçim OOF aday havuzunda yapıldığı için hidden testte model-selection iyimserliği riski vardır; yine de F1'i koruyup MCC'yi artıran en net lokal sinyal budur.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[panel_cols].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
