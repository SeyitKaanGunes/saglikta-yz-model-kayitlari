from __future__ import annotations

import argparse
import itertools
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fine_f1_blend_search import ROOT, format_float, markdown_table, metrics_from_counts, summary_rows
from select_mcc_constrained_mixed_candidates import (
    DEFAULT_BASELINE_RUN,
    DEFAULT_CANDIDATE_FILES,
    load_candidates,
    make_selected_predictions,
    safe_slug,
    source_transform,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select mixed candidate sources to improve pooled MCC without lowering pooled F1.")
    parser.add_argument("--candidate-files", nargs="+", default=[str(path) for path in DEFAULT_CANDIDATE_FILES])
    parser.add_argument("--baseline-run", default=str(DEFAULT_BASELINE_RUN))
    parser.add_argument("--threshold-policy", default="best_f1_threshold", choices=["best_f1_threshold", "best_mcc_threshold", "05"])
    parser.add_argument("--topn-per-panel", type=int, default=40, help="Per-panel top candidates from F1 and MCC rankings.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    return parser.parse_args()


def baseline_pooled_f1(baseline_run: Path, suffix: str) -> float:
    summary = pd.read_csv(baseline_run / "selected_summary.csv")
    return float(summary[summary["threshold_policy"].eq(suffix)]["f1"].iloc[0])


def candidate_shortlist(candidates: pd.DataFrame, suffix: str, topn: int) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    f1_col = f"f1_{suffix}"
    mcc_col = f"mcc_{suffix}"
    count_cols = [f"{name}_{suffix}" for name in ["tn", "fp", "fn", "tp"]]
    shortlists: list[pd.DataFrame] = []
    rows: list[dict[str, Any]] = []
    for dataset, group in candidates.groupby("dataset", sort=True):
        deduped = group.drop_duplicates([f1_col, mcc_col, *count_cols]).copy()
        top = pd.concat(
            [
                deduped.sort_values([f1_col, mcc_col], ascending=[False, False]).head(topn),
                deduped.sort_values([mcc_col, f1_col], ascending=[False, False]).head(topn),
            ]
        ).drop_duplicates([f1_col, mcc_col, *count_cols])
        shortlists.append(top.reset_index(drop=True))
        rows.append(
            {
                "dataset": dataset,
                "deduped_candidate_count": int(len(deduped)),
                "shortlist_count": int(len(top)),
                "best_shortlist_f1": float(top[f1_col].max()),
                "best_shortlist_mcc": float(top[mcc_col].max()),
            }
        )
    return shortlists, pd.DataFrame(rows)


def aggregate_counts(combo: tuple[dict[str, Any], ...], suffix: str) -> dict[str, int]:
    return {name: int(sum(int(row[f"{name}_{suffix}"]) for row in combo)) for name in ["tn", "fp", "fn", "tp"]}


def combo_scores(combo: tuple[dict[str, Any], ...], suffix: str) -> dict[str, float]:
    pooled = metrics_from_counts(aggregate_counts(combo, suffix))
    return {
        "pooled_f1": float(pooled["f1"]),
        "pooled_mcc": float(pooled["mcc"]),
        "macro_f1": float(np.mean([row[f"f1_{suffix}"] for row in combo])),
        "macro_mcc": float(np.mean([row[f"mcc_{suffix}"] for row in combo])),
    }


def select_best_combo(shortlists: list[pd.DataFrame], suffix: str, min_pooled_f1: float) -> tuple[pd.DataFrame, dict[str, float]]:
    best: tuple[float, float, float, tuple[dict[str, Any], ...], dict[str, float]] | None = None
    for combo in itertools.product(*[shortlist.to_dict("records") for shortlist in shortlists]):
        scores = combo_scores(combo, suffix)
        if scores["pooled_f1"] >= min_pooled_f1 - 1e-12:
            key = (scores["pooled_mcc"], scores["pooled_f1"], scores["macro_f1"])
            if best is None or key > best[:3]:
                best = (key[0], key[1], key[2], combo, scores)

    if best is None:
        raise ValueError(f"No candidate combo satisfies pooled F1 >= {min_pooled_f1:.12f}")
    return pd.DataFrame(list(best[3])).reset_index(drop=True), best[4]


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
    min_pooled_f1 = baseline_pooled_f1(baseline_run, suffix)
    shortlists, shortlist_summary = candidate_shortlist(candidates, suffix, args.topn_per_panel)
    selected, optimized_scores = select_best_combo(shortlists, suffix, min_pooled_f1)
    selected["source_transform"] = selected["candidate_source"].map(source_transform)
    selected_predictions = make_selected_predictions(selected)
    selected_summary = summary_rows(selected)
    pooled_summary = pd.DataFrame([{f"threshold_policy": suffix, **aggregate_counts(tuple(selected.to_dict("records")), suffix), **metrics_from_counts(aggregate_counts(tuple(selected.to_dict("records")), suffix))}])

    run_dir.mkdir(parents=True)
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False)
    selected_predictions.to_csv(run_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False)
    pooled_summary.to_csv(run_dir / "pooled_summary.csv", index=False)
    shortlist_summary.to_csv(run_dir / "candidate_shortlist_summary.csv", index=False)

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "pooled_mcc_constrained_mixed_candidate_selection",
        "baseline_run": str(baseline_run.relative_to(ROOT)),
        "threshold_policy": suffix,
        "min_pooled_f1": min_pooled_f1,
        "topn_per_panel": args.topn_per_panel,
        "candidate_files": [str(Path(path).resolve().relative_to(ROOT)) for path in args.candidate_files],
        "candidate_count": int(len(candidates)),
        "optimized_scores": optimized_scores,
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

    notes = f"""# Pooled MCC constrained mixed candidate selection - {run_id}

## Amaç
Pooled/global F1'i düşürmeden pooled MCC'yi artırmak. Bu, şartnamedeki F1 tek TP/FP/FN toplamı olarak hesaplanıyorsa daha doğru optimizasyon çizgisidir.

Baseline: `{baseline_run.relative_to(ROOT)}`.
Threshold policy: `{suffix}`.
Şart: `pooled F1 >= {min_pooled_f1:.12f}`.
Shortlist: her panel için F1 ve MCC sıralamalarından ilk `{args.topn_per_panel}` aday.

## Seçilen Panel Adayları
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Kombinasyon Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## Shortlist Özeti
{markdown_table(format_float(shortlist_summary, ["best_shortlist_f1", "best_shortlist_mcc"]))}

## Dosyalar
- `selected_panel_blends.csv`: panel bazlı seçilen raw/rank/logit adayları.
- `selected_blend_predictions.csv`: seçilen adayların doğru transformla yeniden üretilmiş OOF skorları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `pooled_summary.csv`: optimize edilen pooled metrik.
- `candidate_shortlist_summary.csv`: panel bazlı shortlist boyutu.
- `model_params.json`: baseline, aday dosyaları ve F1 kısıtı.

## Not
Macro F1 değil, pooled F1 korunur. Resmi hesap macro ise `16.33` daha iyi; resmi hesap pooled ise bu koşu daha güçlü MCC/F1 dengesi verir.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[panel_cols].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
