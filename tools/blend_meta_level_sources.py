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

from fine_f1_blend_search import ROOT, apply_weights, format_float, markdown_table, metrics_from_counts, score_candidate, summary_rows


DEFAULT_SOURCES: dict[str, tuple[str, str]] = {
    "ensemble_missing_meta_18_33": ("ensemble", "seyitkaangunes_28.05.2026-18.33"),
    "ensemble_fp_aware_19_37": ("ensemble", "seyitkaangunes_28.05.2026-19.37"),
    "catboost_meta_macro_20_31": ("catboost", "seyitkaangunes_03.06.2026-20.31"),
    "catboost_meta_pooled_20_32": ("catboost", "seyitkaangunes_03.06.2026-20.32"),
}
SELECTION_MODES = ["macro_mcc_constrained", "pooled_mcc_constrained"]
THRESHOLD_POLICIES = ["best_f1_threshold", "best_mcc_threshold"]
SOURCE_TRANSFORMS = ["none", "rank", "rank_sqrt", "rank_square"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blend high-level ensemble/meta source probabilities panel-wise.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--step", type=float, default=0.02, help="Simplex grid step for source weights.")
    parser.add_argument("--selection-mode", default="pooled_mcc_constrained", choices=SELECTION_MODES)
    parser.add_argument("--threshold-policy", default="best_mcc_threshold", choices=THRESHOLD_POLICIES)
    parser.add_argument(
        "--baseline-run",
        default=str(ROOT / "ensemble" / "seyitkaangunes_28.05.2026-18.33"),
        help="Run whose selected_summary.csv F1 is preserved.",
    )
    parser.add_argument("--topn-per-panel", type=int, default=60, help="Only used for pooled selection.")
    parser.add_argument("--max-candidates", type=int, default=120_000)
    parser.add_argument("--source-transform", default="none", choices=SOURCE_TRANSFORMS)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def load_source(source_name: str, family: str, run_id: str) -> pd.DataFrame:
    path = ROOT / family / run_id / "selected_blend_predictions.csv"
    df = pd.read_csv(path)
    required = {"dataset", "fold", "Variant_ID", "y_true", "blend_y_prob"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return (
        df[["dataset", "fold", "Variant_ID", "y_true", "blend_y_prob"]]
        .rename(columns={"blend_y_prob": source_name})
        .sort_values(["dataset", "fold", "Variant_ID"])
        .reset_index(drop=True)
    )


def aligned_predictions() -> pd.DataFrame:
    items = list(DEFAULT_SOURCES.items())
    first_name, (first_family, first_run) = items[0]
    merged = load_source(first_name, first_family, first_run)
    for source_name, (family, run_id) in items[1:]:
        merged = merged.merge(
            load_source(source_name, family, run_id),
            on=["dataset", "fold", "Variant_ID", "y_true"],
            how="inner",
            validate="one_to_one",
        )
    return merged.sort_values(["dataset", "fold", "Variant_ID"]).reset_index(drop=True)


def transform_predictions(df: pd.DataFrame, transform: str) -> pd.DataFrame:
    if transform == "none":
        return df.copy()
    out = df.copy()
    sources = list(DEFAULT_SOURCES)
    for dataset, idx in out.groupby("dataset").groups.items():
        source_values = out.loc[idx, sources].astype(float)
        ranks = source_values.rank(method="average", pct=True)
        if transform == "rank":
            transformed = ranks
        elif transform == "rank_sqrt":
            transformed = np.sqrt(ranks)
        elif transform == "rank_square":
            transformed = ranks**2
        else:
            raise ValueError(f"Unknown source transform: {transform}")
        out.loc[idx, sources] = transformed.to_numpy()
    return out


def integer_compositions(total: int, parts: int) -> list[tuple[int, ...]]:
    if parts == 1:
        return [(total,)]
    output: list[tuple[int, ...]] = []
    for value in range(total + 1):
        for rest in integer_compositions(total - value, parts - 1):
            output.append((value, *rest))
    return output


def candidate_weights(step: float) -> list[tuple[str, dict[str, float]]]:
    sources = list(DEFAULT_SOURCES)
    units = int(round(1.0 / step))
    if not math.isclose(units * step, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Step must divide 1.0 closely enough: {step}")
    candidates: list[tuple[str, dict[str, float]]] = []
    for comp in integer_compositions(units, len(sources)):
        weights = {source: value / units for source, value in zip(sources, comp) if value > 0}
        label = "+".join(f"{source}:{weight:.2f}" for source, weight in weights.items())
        candidates.append((label, weights))
    return candidates


def evaluate_candidates(predictions: pd.DataFrame, step: float) -> pd.DataFrame:
    candidates = candidate_weights(step)
    rows: list[dict[str, Any]] = []
    for dataset, group in predictions.groupby("dataset", sort=True):
        y_true = group["y_true"].to_numpy(dtype=int)
        for label, weights in candidates:
            y_prob = apply_weights(group, weights)
            rows.append(score_candidate(dataset, label, weights, y_true, y_prob))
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

    best: tuple[float, float, float, tuple[dict[str, Any], ...]] | None = None
    for combo in itertools.product(*[front.to_dict("records") for front in fronts]):
        scores = combo_metrics(combo, suffix)
        if scores["macro_f1"] >= min_macro_f1 - 1e-12:
            key = (scores["macro_mcc"], scores["pooled_mcc"], scores["pooled_f1"])
            if best is None or key > best[:3]:
                best = (key[0], key[1], key[2], combo)
    if best is None:
        raise ValueError(f"No macro-constrained combo satisfies macro F1 >= {min_macro_f1:.12f}")

    frontier_summary = pd.DataFrame(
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
    return pd.DataFrame(list(best[3])).reset_index(drop=True), frontier_summary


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


def make_selected_predictions(predictions: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for _, row in selected.iterrows():
        dataset = str(row["dataset"])
        weights = json.loads(row["weights_json"])
        group = predictions[predictions["dataset"].eq(dataset)].copy()
        group["blend_y_prob"] = apply_weights(group, weights)
        group["blend"] = row["blend"]
        group["source_transform"] = row["source_transform"]
        group["best_f1_threshold"] = float(row["best_f1_threshold"])
        group["best_mcc_threshold"] = float(row["best_mcc_threshold"])
        group["blend_y_pred_05"] = (group["blend_y_prob"] >= 0.5).astype(int)
        group["blend_y_pred_best_f1"] = (group["blend_y_prob"] >= float(row["best_f1_threshold"])).astype(int)
        group["blend_y_pred_best_mcc"] = (group["blend_y_prob"] >= float(row["best_mcc_threshold"])).astype(int)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def write_notes(
    run_dir: Path,
    run_id: str,
    args: argparse.Namespace,
    selected: pd.DataFrame,
    selected_summary: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    frontier_summary: pd.DataFrame,
) -> None:
    suffix = args.threshold_policy
    baseline_row = baseline_summary[baseline_summary["threshold_policy"].eq(suffix)].iloc[0]
    selected_row = selected_summary[selected_summary["threshold_policy"].eq(suffix)].iloc[0]
    delta = {
        "macro_f1": float(selected_row["macro_f1"] - baseline_row["macro_f1"]),
        "macro_mcc": float(selected_row["macro_mcc"] - baseline_row["macro_mcc"]),
        "pooled_f1": float(selected_row["f1"] - baseline_row["f1"]),
        "pooled_mcc": float(selected_row["mcc"] - baseline_row["mcc"]),
        "fp": int(selected_row["fp"] - baseline_row["fp"]),
        "fn": int(selected_row["fn"] - baseline_row["fn"]),
    }
    panel_cols = [
        "dataset",
        "blend",
        f"f1_{suffix}",
        f"mcc_{suffix}",
        f"balanced_accuracy_{suffix}",
        f"tn_{suffix}",
        f"fp_{suffix}",
        f"fn_{suffix}",
        f"tp_{suffix}",
    ]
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
    panel_float_cols = [f"f1_{suffix}", f"mcc_{suffix}", f"balanced_accuracy_{suffix}"]
    sources = "\n".join(f"- `{name}`: `{family}/{run}`" for name, (family, run) in DEFAULT_SOURCES.items())
    notes = f"""# Meta-level source blend - {run_id}

## Amaç
Mevcut güçlü ensemble/meta adaylarını ve yeni CatBoost missingness-meta adaylarını aynı panel bazlı blend havuzunda aramak.

Selection mode: `{args.selection_mode}`.
Threshold policy: `{args.threshold_policy}`.
Source transform: `{args.source_transform}`.
Step: `{args.step}`.
F1 constraint baseline: `{Path(args.baseline_run).resolve().relative_to(ROOT)}`.

## Kaynaklar
{sources}

## Baseline'a Göre Delta
- Macro F1 delta: `{delta['macro_f1']:.6f}`
- Macro MCC delta: `{delta['macro_mcc']:.6f}`
- Pooled F1 delta: `{delta['pooled_f1']:.6f}`
- Pooled MCC delta: `{delta['pooled_mcc']:.6f}`
- FP delta: `{delta['fp']}`
- FN delta: `{delta['fn']}`

## Seçilen Panel Blendleri
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Kombinasyon Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## Baseline Özeti
{markdown_table(format_float(baseline_summary, summary_float_cols))}

## Frontier/Shortlist Özeti
{markdown_table(format_float(frontier_summary, [col for col in frontier_summary.columns if col.startswith("best_")]))}

## Dosyalar
- `all_meta_source_blend_candidates.csv`: panel bazlı tüm kaynak-blend adayları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel blendleri.
- `selected_blend_predictions.csv`: seçilen blendlerin OOF olasılıkları ve kararları.
- `selected_summary.csv`: macro ve pooled metrikler.
- `frontier_summary.csv`: panel bazlı frontier/shortlist özeti.
- `model_params.json`: kaynaklar ve seçim kısıtları.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    baseline_run = Path(args.baseline_run).resolve()
    predictions = transform_predictions(aligned_predictions(), args.source_transform)
    candidate_df = evaluate_candidates(predictions, args.step)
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
        "experiment_type": "meta_level_source_blend",
        "sources": {name: {"family": family, "run_id": run} for name, (family, run) in DEFAULT_SOURCES.items()},
        "baseline_run": str(baseline_run.relative_to(ROOT)),
        "selection_mode": args.selection_mode,
        "threshold_policy": args.threshold_policy,
        "source_transform": args.source_transform,
        "step": args.step,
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
