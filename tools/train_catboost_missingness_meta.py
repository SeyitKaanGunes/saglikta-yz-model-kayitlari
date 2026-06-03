from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from analyze_error_missingness import add_missingness_features, raw_feature_frame
from fine_f1_blend_search import (
    ROOT,
    format_float,
    markdown_table,
    metrics_from_counts,
    score_candidate,
    summary_rows,
)
from train_missingness_meta_ensemble import model_specs, parse_alpha_grid


DEFAULT_BASE_RUN = ROOT / "catboost" / "seyitkaangunes_28.05.2026-00.10"
THRESHOLD_POLICIES = ["best_f1_threshold", "best_mcc_threshold"]
SELECTION_MODES = ["macro_mcc_constrained", "pooled_mcc_constrained"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CatBoost-only missingness-aware meta layer.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--base-run", default=str(DEFAULT_BASE_RUN), help="CatBoost seed ensemble run with cv_predictions.csv.")
    parser.add_argument("--baseline-run", default=str(DEFAULT_BASE_RUN), help="CatBoost run whose F1 is used as the constraint.")
    parser.add_argument("--threshold-policy", default="best_mcc_threshold", choices=THRESHOLD_POLICIES)
    parser.add_argument("--selection-mode", default="macro_mcc_constrained", choices=SELECTION_MODES)
    parser.add_argument(
        "--alpha-grid",
        default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.60,0.70,0.80,0.90,1.00",
        help="Comma-separated weights for final=(1-alpha)*catboost_seed+alpha*meta.",
    )
    parser.add_argument("--topn-per-panel", type=int, default=45, help="Only used for pooled selection.")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def load_base_predictions(base_run: Path) -> pd.DataFrame:
    path = base_run / "cv_predictions.csv"
    df = pd.read_csv(path)
    required = {"dataset", "fold", "Variant_ID", "y_true", "y_prob"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df.sort_values(["dataset", "fold", "Variant_ID"]).reset_index(drop=True)


def seed_probability_columns(df: pd.DataFrame) -> list[str]:
    cols = [col for col in df.columns if col.startswith("y_prob_seed_")]
    return sorted(cols)


def add_probability_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    seed_cols = seed_probability_columns(out)
    if not seed_cols:
        seed_cols = ["y_prob"]

    seed_probs = out[seed_cols].astype(float)
    out["catboost_seed_ensemble"] = out["y_prob"].astype(float)
    out["seed_prob_mean"] = seed_probs.mean(axis=1)
    out["seed_prob_std"] = seed_probs.std(axis=1).fillna(0.0)
    out["seed_prob_min"] = seed_probs.min(axis=1)
    out["seed_prob_max"] = seed_probs.max(axis=1)
    out["seed_prob_range"] = out["seed_prob_max"] - out["seed_prob_min"]
    out["seed_prob_median"] = seed_probs.median(axis=1)
    for col in seed_cols:
        out[f"{col}_minus_ensemble"] = out[col].astype(float) - out["catboost_seed_ensemble"]

    prob_cols = [
        "catboost_seed_ensemble",
        *seed_cols,
        "seed_prob_mean",
        "seed_prob_std",
        "seed_prob_min",
        "seed_prob_max",
        "seed_prob_range",
        "seed_prob_median",
        *[f"{col}_minus_ensemble" for col in seed_cols],
    ]
    return out, prob_cols


def build_training_table(base_preds: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, Any]]:
    raw, raw_feature_cols, numeric_cols, categorical_cols = raw_feature_frame()
    missing_features, mask_cols, prefix_cols = add_missingness_features(raw, raw_feature_cols, numeric_cols, categorical_cols)
    raw_keys = raw[["dataset", "Variant_ID", "raw_label"]].copy()
    raw_missing = pd.concat([raw_keys, missing_features], axis=1)

    prob_df, prob_cols = add_probability_features(base_preds)
    table = prob_df.merge(raw_missing, on=["dataset", "Variant_ID"], how="left", validate="one_to_one")
    if table["raw_label"].isna().any():
        raise ValueError("Base predictions could not be aligned with raw train frames.")
    if not (table["raw_label"].astype(int).to_numpy() == table["y_true"].astype(int).to_numpy()).all():
        raise ValueError("Raw labels and base labels are not aligned.")

    summary_missing_cols = [
        col
        for col in table.columns
        if col.startswith("missing_") and (col.endswith("_rate") or col.endswith("_count"))
    ]
    feature_sets = {
        "probability_only": prob_cols,
        "probability_summary_missing": [*prob_cols, *summary_missing_cols],
        "probability_full_missing": [*prob_cols, *summary_missing_cols, *mask_cols],
    }
    metadata = {
        "raw_feature_count": len(raw_feature_cols),
        "numeric_feature_count": len(numeric_cols),
        "categorical_feature_count": len(categorical_cols),
        "probability_feature_count": len(prob_cols),
        "summary_missing_feature_count": len(summary_missing_cols),
        "mask_feature_count": len(mask_cols),
        "seed_probability_columns": seed_probability_columns(base_preds),
        "prefix_counts": {prefix: len(cols) for prefix, cols in sorted(prefix_cols.items())},
    }
    return table, feature_sets, metadata


def crossfit_meta_predictions(table: pd.DataFrame, feature_sets: dict[str, list[str]]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for spec in model_specs():
        spec_parts: list[pd.DataFrame] = []
        feature_cols = feature_sets[spec.feature_set]
        for dataset, dataset_part in table.groupby("dataset", sort=True):
            part = dataset_part.sort_values(["fold", "Variant_ID"]).copy()
            y = part["y_true"].astype(int).to_numpy()
            X = part[feature_cols].astype(float).to_numpy()
            folds = part["fold"].to_numpy()
            probs = np.full(len(part), np.nan, dtype=float)
            for fold in sorted(np.unique(folds)):
                train_idx = folds != fold
                valid_idx = folds == fold
                if len(np.unique(y[train_idx])) < 2:
                    probs[valid_idx] = float(y[train_idx].mean())
                    continue
                estimator = clone(spec.estimator)
                estimator.fit(X[train_idx], y[train_idx])
                probs[valid_idx] = estimator.predict_proba(X[valid_idx])[:, 1]
            out = part[["dataset", "fold", "Variant_ID", "y_true", "catboost_seed_ensemble"]].copy()
            out["meta_model"] = spec.name
            out["feature_set"] = spec.feature_set
            out["meta_y_prob"] = probs
            spec_parts.append(out)
        parts.append(pd.concat(spec_parts, ignore_index=True))
    return pd.concat(parts, ignore_index=True)


def evaluate_candidates(
    table: pd.DataFrame,
    meta_predictions: pd.DataFrame,
    alphas: list[float],
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    rows: list[dict[str, Any]] = []
    probability_cache: dict[tuple[str, str], np.ndarray] = {}

    for dataset, part in table.groupby("dataset", sort=True):
        y_true = part["y_true"].to_numpy(dtype=int)
        base_prob = part["catboost_seed_ensemble"].to_numpy(dtype=float)
        label = "catboost_seed_baseline_alpha_0"
        probability_cache[(dataset, label)] = base_prob
        row = score_candidate(dataset, label, {"alpha": 0.0}, y_true, base_prob)
        row.update({"meta_model": "baseline", "feature_set": "catboost_seed_ensemble", "alpha": 0.0})
        rows.append(row)

    for (dataset, meta_model, feature_set), part in meta_predictions.groupby(["dataset", "meta_model", "feature_set"], sort=True):
        aligned = table[table["dataset"].eq(dataset)].sort_values(["fold", "Variant_ID"]).copy()
        part = part.sort_values(["fold", "Variant_ID"]).copy()
        if not aligned[["fold", "Variant_ID", "y_true"]].reset_index(drop=True).equals(
            part[["fold", "Variant_ID", "y_true"]].reset_index(drop=True)
        ):
            raise ValueError(f"Meta predictions are not aligned for {dataset}/{meta_model}.")

        y_true = aligned["y_true"].to_numpy(dtype=int)
        base_prob = aligned["catboost_seed_ensemble"].to_numpy(dtype=float)
        meta_prob = part["meta_y_prob"].to_numpy(dtype=float)
        for alpha in alphas:
            final_prob = ((1.0 - alpha) * base_prob) + (alpha * meta_prob)
            label = f"{meta_model}|{feature_set}|alpha={alpha:.2f}"
            probability_cache[(dataset, label)] = final_prob
            row = score_candidate(dataset, label, {"alpha": alpha, "meta_model": meta_model}, y_true, final_prob)
            row.update({"meta_model": meta_model, "feature_set": feature_set, "alpha": alpha})
            rows.append(row)

    return pd.DataFrame(rows), probability_cache


def baseline_summary_from_predictions(base_preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset, part in base_preds.groupby("dataset", sort=True):
        rows.append(
            score_candidate(
                dataset,
                "catboost_seed_baseline_alpha_0",
                {"alpha": 0.0},
                part["y_true"].to_numpy(dtype=int),
                part["y_prob"].to_numpy(dtype=float),
            )
        )
    return summary_rows(pd.DataFrame(rows))


def baseline_f1(baseline_run: Path, threshold_policy: str, selection_mode: str) -> float:
    baseline_preds = load_base_predictions(baseline_run)
    summary = baseline_summary_from_predictions(baseline_preds)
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


def make_selected_predictions(
    table: pd.DataFrame,
    selected: pd.DataFrame,
    probability_cache: dict[tuple[str, str], np.ndarray],
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    base_cols = [
        "dataset",
        "fold",
        "Variant_ID",
        "y_true",
        "catboost_seed_ensemble",
        *seed_probability_columns(table),
        "seed_prob_std",
        "seed_prob_range",
        "missing_total_rate",
        "missing_AL_rate",
        "missing_EK_rate",
        "missing_CAT_rate",
        "missing_AA_rate",
    ]
    base_cols = [col for col in base_cols if col in table.columns]
    for _, row in selected.iterrows():
        dataset = str(row["dataset"])
        label = str(row["blend"])
        group = table[table["dataset"].eq(dataset)].sort_values(["fold", "Variant_ID"]).copy()
        out = group[base_cols].copy()
        out["base_y_prob"] = group["catboost_seed_ensemble"].to_numpy(dtype=float)
        out["blend_y_prob"] = probability_cache[(dataset, label)]
        out["y_prob"] = out["blend_y_prob"]
        out["blend"] = label
        out["source_transform"] = "catboost_missingness_meta"
        out["meta_model"] = row["meta_model"]
        out["feature_set"] = row["feature_set"]
        out["alpha"] = float(row["alpha"])
        out["best_f1_threshold"] = float(row["best_f1_threshold"])
        out["best_mcc_threshold"] = float(row["best_mcc_threshold"])
        out["blend_y_pred_05"] = (out["blend_y_prob"] >= 0.5).astype(int)
        out["blend_y_pred_best_f1"] = (out["blend_y_prob"] >= float(row["best_f1_threshold"])).astype(int)
        out["blend_y_pred_best_mcc"] = (out["blend_y_prob"] >= float(row["best_mcc_threshold"])).astype(int)
        out["y_pred_05"] = out["blend_y_pred_05"]
        out["y_pred_best_threshold"] = out["blend_y_pred_best_f1"]
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def fit_final_meta_models(
    run_dir: Path,
    table: pd.DataFrame,
    selected: pd.DataFrame,
    feature_sets: dict[str, list[str]],
) -> list[dict[str, Any]]:
    saved: list[dict[str, Any]] = []
    specs = {spec.name: spec for spec in model_specs()}
    models_dir = run_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for _, row in selected.iterrows():
        if str(row["meta_model"]) == "baseline" or float(row["alpha"]) == 0.0:
            continue
        dataset = str(row["dataset"])
        spec = specs[str(row["meta_model"])]
        feature_cols = feature_sets[str(row["feature_set"])]
        part = table[table["dataset"].eq(dataset)].sort_values(["fold", "Variant_ID"]).copy()
        estimator = clone(spec.estimator)
        estimator.fit(part[feature_cols].astype(float).to_numpy(), part["y_true"].astype(int).to_numpy())
        dataset_dir = models_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        path = dataset_dir / f"{spec.name}.joblib"
        joblib.dump({"estimator": estimator, "feature_cols": feature_cols}, path)
        saved.append(
            {
                "dataset": dataset,
                "meta_model": spec.name,
                "feature_set": str(row["feature_set"]),
                "path": str(path.relative_to(run_dir)),
                "n_features": len(feature_cols),
            }
        )
    return saved


def write_notes(
    run_dir: Path,
    run_id: str,
    args: argparse.Namespace,
    selected: pd.DataFrame,
    selected_summary: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    frontier_summary: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    suffix = args.threshold_policy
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

    notes = f"""# CatBoost missingness-aware meta layer - {run_id}

## Amaç
CatBoost panel seed ensemble (`{Path(args.base_run).resolve().relative_to(ROOT)}`) olasılıklarını 18.33 mantığıyla ikinci katta missingness-aware meta modele sokmak.

Meta tahminler fold dışı üretilir: her fold için meta-model sadece diğer fold'larda eğitilir.

Selection mode: `{args.selection_mode}`.
Threshold policy: `{args.threshold_policy}`.
F1 constraint baseline: `{Path(args.baseline_run).resolve().relative_to(ROOT)}`.

## Baseline'a Göre Delta
- Macro F1 delta: `{delta['macro_f1']:.6f}`
- Macro MCC delta: `{delta['macro_mcc']:.6f}`
- Pooled F1 delta: `{delta['pooled_f1']:.6f}`
- Pooled MCC delta: `{delta['pooled_mcc']:.6f}`
- FP delta: `{delta['fp']}`
- FN delta: `{delta['fn']}`

## Seçilen Panel Adayları
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Kombinasyon Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## CatBoost Seed Baseline Özeti
{markdown_table(format_float(baseline_summary, summary_float_cols))}

## Frontier/Shortlist Özeti
{markdown_table(format_float(frontier_summary, [col for col in frontier_summary.columns if col.startswith("best_")]))}

## Feature Katmanları
- Probability features: CatBoost seed ensemble probability, per-seed probabilities, seed disagreement/range.
- Summary missingness: total/prefix/numeric/categorical missing counts and rates.
- Full missingness: summary missingness plus raw per-column missing indicators.
- Raw feature count: `{metadata['raw_feature_count']}`.
- Missing mask feature count: `{metadata['mask_feature_count']}`.

## Dosyalar
- `all_meta_candidate_scores.csv`: her dataset/meta-model/alpha adayının OOF metrikleri.
- `meta_model_oof_predictions.csv`: alpha karışımı öncesi fold dışı meta-model olasılıkları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: seçilen adayların OOF final olasılıkları ve kararları.
- `cv_predictions.csv`: CatBoost ailesiyle uyumlu seçilen final OOF olasılıkları.
- `selected_summary.csv`: macro ve pooled metrik özeti.
- `baseline_summary.csv`: CatBoost seed baseline exact-threshold özeti.
- `models/`: full OOF table üzerinde fit edilmiş final meta modeller.
- `model_params.json`: kaynak run, feature set ve model parametreleri.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    base_run = Path(args.base_run).resolve()
    baseline_run = Path(args.baseline_run).resolve()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "catboost" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    base_preds = load_base_predictions(base_run)
    table, feature_sets, metadata = build_training_table(base_preds)
    alphas = parse_alpha_grid(args.alpha_grid)
    meta_predictions = crossfit_meta_predictions(table, feature_sets)
    candidate_scores, probability_cache = evaluate_candidates(table, meta_predictions, alphas)

    min_f1 = baseline_f1(baseline_run, args.threshold_policy, args.selection_mode)
    if args.selection_mode == "macro_mcc_constrained":
        selected, frontier_summary = select_macro(candidate_scores, args.threshold_policy, min_f1)
    else:
        selected, frontier_summary = select_pooled(candidate_scores, args.threshold_policy, min_f1, args.topn_per_panel)

    selected_preds = make_selected_predictions(table, selected, probability_cache)
    selected_summary = summary_rows(selected)
    baseline_summary = baseline_summary_from_predictions(load_base_predictions(baseline_run))

    run_dir.mkdir(parents=True)
    saved_meta_models = fit_final_meta_models(run_dir, table, selected, feature_sets)
    candidate_scores.to_csv(run_dir / "all_meta_candidate_scores.csv", index=False, float_format="%.17g")
    meta_predictions.to_csv(run_dir / "meta_model_oof_predictions.csv", index=False, float_format="%.17g")
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False, float_format="%.17g")
    selected_preds.to_csv(run_dir / "selected_blend_predictions.csv", index=False, float_format="%.17g")
    selected_preds.to_csv(run_dir / "cv_predictions.csv", index=False, float_format="%.17g")
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False, float_format="%.17g")
    selected_summary.to_csv(run_dir / "results_summary.csv", index=False, float_format="%.17g")
    baseline_summary.to_csv(run_dir / "baseline_summary.csv", index=False, float_format="%.17g")
    frontier_summary.to_csv(run_dir / "frontier_summary.csv", index=False, float_format="%.17g")

    params = {
        "model_name": "catboost",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "catboost_seed_missingness_aware_meta_layer",
        "base_run": str(base_run.relative_to(ROOT)),
        "baseline_run": str(baseline_run.relative_to(ROOT)),
        "threshold_policy": args.threshold_policy,
        "selection_mode": args.selection_mode,
        "min_f1_constraint": min_f1,
        "alpha_grid": alphas,
        "feature_sets": {name: len(cols) for name, cols in feature_sets.items()},
        "metadata": metadata,
        "saved_meta_models": saved_meta_models,
        "model_specs": [
            {
                "name": spec.name,
                "feature_set": spec.feature_set,
                "estimator": repr(spec.estimator),
            }
            for spec in model_specs()
        ],
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    write_notes(run_dir, run_id, args, selected, selected_summary, baseline_summary, frontier_summary, metadata)

    suffix = args.threshold_policy
    print(run_dir)
    print(selected[["dataset", "meta_model", "feature_set", "alpha", f"f1_{suffix}", f"mcc_{suffix}", f"fp_{suffix}", f"fn_{suffix}"]].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
