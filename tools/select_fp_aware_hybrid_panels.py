from __future__ import annotations

import argparse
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
    format_float,
    markdown_table,
    metrics_from_counts,
    summary_rows,
)


DEFAULT_CANDIDATE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-18.33"
DEFAULT_CONSTRAINT_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-17.51"
DEFAULT_LOCKED_DATASETS = "cftr,kanser"
DEFAULT_VARIABLE_DATASETS = "master,pah"
MODES = ["macro_f1_fp_constrained", "pooled_f1_fp_constrained", "min_fp_macro_guard"]
THRESHOLD_POLICIES = ["best_f1_threshold", "best_mcc_threshold"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select FP-aware hybrid panels while locking selected datasets.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--candidate-run", default=str(DEFAULT_CANDIDATE_RUN), help="Run with all_meta_candidate_scores.csv.")
    parser.add_argument("--lock-run", default=str(DEFAULT_CANDIDATE_RUN), help="Run whose selected rows are locked.")
    parser.add_argument("--constraint-run", default=str(DEFAULT_CONSTRAINT_RUN), help="Run providing F1/FP constraints.")
    parser.add_argument("--locked-datasets", default=DEFAULT_LOCKED_DATASETS)
    parser.add_argument("--variable-datasets", default=DEFAULT_VARIABLE_DATASETS)
    parser.add_argument("--mode", default="macro_f1_fp_constrained", choices=MODES)
    parser.add_argument("--threshold-policy", default="best_mcc_threshold", choices=THRESHOLD_POLICIES)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def parse_dataset_list(value: str) -> list[str]:
    return [part.strip().lower() for part in value.split(",") if part.strip()]


def threshold_row(summary_path: Path, threshold_policy: str) -> pd.Series:
    summary = pd.read_csv(summary_path)
    rows = summary[summary["threshold_policy"].eq(threshold_policy)]
    if rows.empty:
        raise ValueError(f"{summary_path} has no row for threshold policy {threshold_policy}")
    return rows.iloc[0]


def metric_suffix(threshold_policy: str) -> str:
    return threshold_policy


def score_combo(rows: list[dict[str, Any]], suffix: str) -> dict[str, Any]:
    counts = {
        name: int(sum(int(row[f"{name}_{suffix}"]) for row in rows))
        for name in ["tn", "fp", "fn", "tp"]
    }
    pooled = metrics_from_counts(counts)
    return {
        "rows": rows,
        "counts": counts,
        "pooled": pooled,
        "macro_f1": float(np.mean([float(row[f"f1_{suffix}"]) for row in rows])),
        "macro_mcc": float(np.mean([float(row[f"mcc_{suffix}"]) for row in rows])),
        "macro_balanced_accuracy": float(np.mean([float(row[f"balanced_accuracy_{suffix}"]) for row in rows])),
    }


def constraint_ok(scores: dict[str, Any], constraint: pd.Series, mode: str) -> bool:
    if mode == "macro_f1_fp_constrained":
        return (
            scores["macro_f1"] >= float(constraint["macro_f1"]) - 1e-12
            and scores["counts"]["fp"] <= int(constraint["fp"])
        )
    if mode == "pooled_f1_fp_constrained":
        return (
            scores["pooled"]["f1"] >= float(constraint["f1"]) - 1e-12
            and scores["counts"]["fp"] <= int(constraint["fp"])
        )
    if mode == "min_fp_macro_guard":
        return (
            scores["macro_f1"] >= float(constraint["macro_f1"]) - 1e-12
            and scores["macro_mcc"] >= float(constraint["macro_mcc"]) - 1e-12
        )
    raise ValueError(f"Unknown mode: {mode}")


def selection_key(scores: dict[str, Any], mode: str) -> tuple[float, ...]:
    counts = scores["counts"]
    pooled = scores["pooled"]
    if mode == "macro_f1_fp_constrained":
        return (
            scores["macro_mcc"],
            pooled["mcc"],
            pooled["f1"],
            -float(counts["fp"]),
            -float(counts["fn"]),
        )
    if mode == "pooled_f1_fp_constrained":
        return (
            pooled["mcc"],
            scores["macro_mcc"],
            scores["macro_f1"],
            -float(counts["fp"]),
            -float(counts["fn"]),
        )
    if mode == "min_fp_macro_guard":
        return (
            -float(counts["fp"]),
            scores["macro_mcc"],
            pooled["mcc"],
            pooled["f1"],
            -float(counts["fn"]),
        )
    raise ValueError(f"Unknown mode: {mode}")


def selected_rows(
    candidate_run: Path,
    lock_run: Path,
    constraint_run: Path,
    locked_datasets: list[str],
    variable_datasets: list[str],
    mode: str,
    threshold_policy: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    suffix = metric_suffix(threshold_policy)
    lock_selected = pd.read_csv(lock_run / "selected_panel_blends.csv")
    all_candidates = pd.read_csv(candidate_run / "all_meta_candidate_scores.csv")
    constraint = threshold_row(constraint_run / "selected_summary.csv", threshold_policy)

    locked_rows = []
    for dataset in locked_datasets:
        matches = lock_selected[lock_selected["dataset"].eq(dataset)]
        if matches.empty:
            raise ValueError(f"Locked dataset {dataset} not found in {lock_run / 'selected_panel_blends.csv'}")
        locked_rows.append(matches.iloc[0].to_dict())

    variable_options = []
    option_summary_rows = []
    dedupe_cols = [
        f"f1_{suffix}",
        f"mcc_{suffix}",
        f"tn_{suffix}",
        f"fp_{suffix}",
        f"fn_{suffix}",
        f"tp_{suffix}",
    ]
    for dataset in variable_datasets:
        group = all_candidates[all_candidates["dataset"].eq(dataset)].copy()
        if group.empty:
            raise ValueError(f"Variable dataset {dataset} not found in {candidate_run / 'all_meta_candidate_scores.csv'}")
        group = group.drop_duplicates(dedupe_cols).reset_index(drop=True)
        variable_options.append(group.to_dict("records"))
        option_summary_rows.append(
            {
                "dataset": dataset,
                "candidate_count": int(len(group)),
                "best_f1": float(group[f"f1_{suffix}"].max()),
                "best_mcc": float(group[f"mcc_{suffix}"].max()),
                "min_fp": int(group[f"fp_{suffix}"].min()),
                "selected_from": "variable",
            }
        )

    best: tuple[tuple[float, ...], dict[str, Any]] | None = None
    for combo in itertools.product(*variable_options):
        scores = score_combo([*locked_rows, *combo], suffix)
        if not constraint_ok(scores, constraint, mode):
            continue
        key = selection_key(scores, mode)
        if best is None or key > best[0]:
            best = (key, scores)

    if best is None:
        raise ValueError(f"No hybrid combo satisfies mode {mode} constraints from {constraint_run}")

    selected = pd.DataFrame(best[1]["rows"]).reset_index(drop=True)
    for dataset in locked_datasets:
        option_summary_rows.append(
            {
                "dataset": dataset,
                "candidate_count": 1,
                "best_f1": float(selected[selected["dataset"].eq(dataset)][f"f1_{suffix}"].iloc[0]),
                "best_mcc": float(selected[selected["dataset"].eq(dataset)][f"mcc_{suffix}"].iloc[0]),
                "min_fp": int(selected[selected["dataset"].eq(dataset)][f"fp_{suffix}"].iloc[0]),
                "selected_from": "locked",
            }
        )

    return selected.sort_values("dataset").reset_index(drop=True), pd.DataFrame(option_summary_rows)


def load_base_prediction_table(candidate_run: Path) -> pd.DataFrame:
    selected_preds = pd.read_csv(candidate_run / "selected_blend_predictions.csv")
    selected_preds = selected_preds.sort_values(["dataset", "fold", "Variant_ID"]).reset_index(drop=True)
    if "base_blend_y_prob" not in selected_preds.columns:
        selected_preds["base_blend_y_prob"] = selected_preds["blend_y_prob"]
    return selected_preds


def probability_for_row(candidate_run: Path, base_table: pd.DataFrame, row: pd.Series) -> np.ndarray:
    dataset = str(row["dataset"])
    group = base_table[base_table["dataset"].eq(dataset)].sort_values(["fold", "Variant_ID"]).copy()
    base_prob = group["base_blend_y_prob"].to_numpy(dtype=float)
    if str(row["meta_model"]) == "baseline" or float(row["alpha"]) == 0.0:
        return base_prob

    meta = pd.read_csv(candidate_run / "meta_model_oof_predictions.csv")
    meta_group = meta[
        meta["dataset"].eq(dataset)
        & meta["meta_model"].eq(str(row["meta_model"]))
        & meta["feature_set"].eq(str(row["feature_set"]))
    ].sort_values(["fold", "Variant_ID"])
    if len(meta_group) != len(group):
        raise ValueError(f"Missing meta predictions for {dataset}/{row['meta_model']}/{row['feature_set']}")
    if not group[["fold", "Variant_ID", "y_true"]].reset_index(drop=True).equals(
        meta_group[["fold", "Variant_ID", "y_true"]].reset_index(drop=True)
    ):
        raise ValueError(f"Meta predictions are not aligned for {dataset}/{row['meta_model']}")
    alpha = float(row["alpha"])
    return ((1.0 - alpha) * base_prob) + (alpha * meta_group["meta_y_prob"].to_numpy(dtype=float))


def make_selected_predictions(candidate_run: Path, selected: pd.DataFrame) -> pd.DataFrame:
    base_table = load_base_prediction_table(candidate_run)
    parts: list[pd.DataFrame] = []
    base_cols = [
        "dataset",
        "fold",
        "Variant_ID",
        "y_true",
        *[source for source in SOURCES if source in base_table.columns],
        "base_blend_y_prob",
        "source_prob_mean",
        "source_prob_std",
        "source_prob_range",
        "missing_total_rate",
        "missing_AL_rate",
        "missing_EK_rate",
        "missing_CAT_rate",
        "missing_AA_rate",
    ]
    base_cols = [col for col in base_cols if col in base_table.columns]
    for _, row in selected.iterrows():
        dataset = str(row["dataset"])
        group = base_table[base_table["dataset"].eq(dataset)].sort_values(["fold", "Variant_ID"]).copy()
        out = group[base_cols].copy()
        out["blend_y_prob"] = probability_for_row(candidate_run, base_table, row)
        out["blend"] = row["blend"]
        out["source_transform"] = "fp_aware_hybrid"
        out["meta_model"] = row["meta_model"]
        out["feature_set"] = row["feature_set"]
        out["alpha"] = float(row["alpha"])
        out["best_f1_threshold"] = float(row["best_f1_threshold"])
        out["best_mcc_threshold"] = float(row["best_mcc_threshold"])
        out["blend_y_pred_05"] = (out["blend_y_prob"] >= 0.5).astype(int)
        out["blend_y_pred_best_f1"] = (out["blend_y_prob"] >= float(row["best_f1_threshold"])).astype(int)
        out["blend_y_pred_best_mcc"] = (out["blend_y_prob"] >= float(row["best_mcc_threshold"])).astype(int)
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def write_notes(
    run_dir: Path,
    args: argparse.Namespace,
    selected: pd.DataFrame,
    selected_summary: pd.DataFrame,
    constraint_summary: pd.DataFrame,
    candidate_summary: pd.DataFrame,
) -> None:
    suffix = metric_suffix(args.threshold_policy)
    constraint_row = constraint_summary[constraint_summary["threshold_policy"].eq(args.threshold_policy)].iloc[0]
    selected_row = selected_summary[selected_summary["threshold_policy"].eq(args.threshold_policy)].iloc[0]
    panel_cols = [
        "dataset",
        "meta_model",
        "feature_set",
        "alpha",
        f"f1_{suffix}",
        f"mcc_{suffix}",
        f"balanced_accuracy_{suffix}",
        f"tn_{suffix}",
        f"fp_{suffix}",
        f"fn_{suffix}",
        f"tp_{suffix}",
    ]
    panel_float_cols = ["alpha", f"f1_{suffix}", f"mcc_{suffix}", f"balanced_accuracy_{suffix}"]
    summary_float_cols = [
        "macro_accuracy",
        "macro_balanced_accuracy",
        "macro_mcc",
        "macro_f1",
        "accuracy",
        "balanced_accuracy",
        "mcc",
        "f1",
        "precision",
        "recall",
        "specificity",
    ]
    delta_lines = [
        f"- Macro F1 delta: `{float(selected_row['macro_f1']) - float(constraint_row['macro_f1']):.6f}`",
        f"- Macro MCC delta: `{float(selected_row['macro_mcc']) - float(constraint_row['macro_mcc']):.6f}`",
        f"- Pooled F1 delta: `{float(selected_row['f1']) - float(constraint_row['f1']):.6f}`",
        f"- Pooled MCC delta: `{float(selected_row['mcc']) - float(constraint_row['mcc']):.6f}`",
        f"- FP delta: `{int(selected_row['fp']) - int(constraint_row['fp'])}`",
        f"- FN delta: `{int(selected_row['fn']) - int(constraint_row['fn'])}`",
    ]

    notes = f"""# FP-aware hybrid panels

## Amaç
`cftr` ve `kanser` panellerini 18.33 çizgisinde kilitleyip, `master` ve `pah` için FP-aware aday seçmek.

Mode: `{args.mode}`.
Threshold policy: `{args.threshold_policy}`.
Candidate run: `{Path(args.candidate_run).resolve().relative_to(ROOT)}`.
Lock run: `{Path(args.lock_run).resolve().relative_to(ROOT)}`.
Constraint run: `{Path(args.constraint_run).resolve().relative_to(ROOT)}`.

## Constraint Run'a Göre Delta
{chr(10).join(delta_lines)}

## Seçilen Paneller
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Kombinasyon Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## Constraint Özeti
{markdown_table(format_float(constraint_summary, summary_float_cols))}

## Aday Havuzu Özeti
{markdown_table(format_float(candidate_summary, ["best_f1", "best_mcc"]))}

## Dosyalar
- `selected_panel_blends.csv`: kilitli ve değişken panellerden seçilen final satırlar.
- `selected_blend_predictions.csv`: seçilen panellerin OOF olasılıkları ve kararları.
- `selected_summary.csv`: macro/pooled metrikler.
- `candidate_pool_summary.csv`: değişken paneller için aday havuzu özeti.
- `model_params.json`: seçim modu ve kısıtlar.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    candidate_run = Path(args.candidate_run).resolve()
    lock_run = Path(args.lock_run).resolve()
    constraint_run = Path(args.constraint_run).resolve()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    locked_datasets = parse_dataset_list(args.locked_datasets)
    variable_datasets = parse_dataset_list(args.variable_datasets)
    selected, candidate_summary = selected_rows(
        candidate_run,
        lock_run,
        constraint_run,
        locked_datasets,
        variable_datasets,
        args.mode,
        args.threshold_policy,
    )
    selected_preds = make_selected_predictions(candidate_run, selected)
    selected_summary = summary_rows(selected)
    constraint_summary = pd.read_csv(constraint_run / "selected_summary.csv")

    run_dir.mkdir(parents=True)
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False, float_format="%.17g")
    selected_preds.to_csv(run_dir / "selected_blend_predictions.csv", index=False, float_format="%.17g")
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False, float_format="%.17g")
    candidate_summary.to_csv(run_dir / "candidate_pool_summary.csv", index=False, float_format="%.17g")
    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "fp_aware_hybrid_panel_selection",
        "candidate_run": str(candidate_run.relative_to(ROOT)),
        "lock_run": str(lock_run.relative_to(ROOT)),
        "constraint_run": str(constraint_run.relative_to(ROOT)),
        "locked_datasets": locked_datasets,
        "variable_datasets": variable_datasets,
        "mode": args.mode,
        "threshold_policy": args.threshold_policy,
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    write_notes(run_dir, args, selected, selected_summary, constraint_summary, candidate_summary)

    suffix = metric_suffix(args.threshold_policy)
    print(run_dir)
    print(selected[["dataset", "meta_model", "alpha", f"f1_{suffix}", f"mcc_{suffix}", f"fp_{suffix}", f"fn_{suffix}"]].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
