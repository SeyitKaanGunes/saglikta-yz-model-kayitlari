from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyze_error_missingness import add_missingness_features, raw_feature_frame
from fine_f1_blend_search import (
    ROOT,
    SOURCES,
    format_float,
    markdown_table,
    metrics_from_counts,
    score_candidate,
    summary_rows,
)


DEFAULT_BASE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-17.51"
DEFAULT_BASELINE_RUN = ROOT / "ensemble" / "seyitkaangunes_28.05.2026-17.51"
THRESHOLD_POLICIES = ["best_f1_threshold", "best_mcc_threshold"]
SELECTION_MODES = ["macro_mcc_constrained", "pooled_mcc_constrained"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    feature_set: str
    estimator: BaseEstimator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train missingness-aware meta ensemble on OOF blend predictions.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--base-run", default=str(DEFAULT_BASE_RUN), help="Run with selected_blend_predictions.csv.")
    parser.add_argument("--baseline-run", default=str(DEFAULT_BASELINE_RUN), help="Run whose F1 is used as the constraint.")
    parser.add_argument("--threshold-policy", default="best_mcc_threshold", choices=THRESHOLD_POLICIES)
    parser.add_argument("--selection-mode", default="macro_mcc_constrained", choices=SELECTION_MODES)
    parser.add_argument(
        "--alpha-grid",
        default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.60,0.70,0.80,0.90,1.00",
        help="Comma-separated blend weights for meta probability: final=(1-alpha)*base+alpha*meta.",
    )
    parser.add_argument("--topn-per-panel", type=int, default=45, help="Only used for pooled selection.")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def parse_alpha_grid(value: str) -> list[float]:
    alphas = sorted({round(float(part.strip()), 8) for part in value.split(",") if part.strip()})
    if any(alpha <= 0 or alpha > 1 for alpha in alphas):
        raise ValueError("Alpha values must be in (0, 1]. Baseline alpha=0 is added automatically.")
    return alphas


def load_base_predictions(base_run: Path) -> pd.DataFrame:
    path = base_run / "selected_blend_predictions.csv"
    df = pd.read_csv(path)
    required = {"dataset", "fold", "Variant_ID", "y_true", "blend_y_prob", *SOURCES}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df.sort_values(["dataset", "fold", "Variant_ID"]).reset_index(drop=True)


def add_probability_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    source_probs = out[SOURCES].astype(float)
    out["source_prob_mean"] = source_probs.mean(axis=1)
    out["source_prob_std"] = source_probs.std(axis=1)
    out["source_prob_min"] = source_probs.min(axis=1)
    out["source_prob_max"] = source_probs.max(axis=1)
    out["source_prob_range"] = out["source_prob_max"] - out["source_prob_min"]
    out["source_prob_median"] = source_probs.median(axis=1)
    out["blend_minus_source_mean"] = out["blend_y_prob"] - out["source_prob_mean"]
    for source in SOURCES:
        out[f"{source}_minus_blend"] = out[source] - out["blend_y_prob"]
    return out


def build_training_table(base_preds: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, Any]]:
    raw, raw_feature_cols, numeric_cols, categorical_cols = raw_feature_frame()
    missing_features, mask_cols, prefix_cols = add_missingness_features(raw, raw_feature_cols, numeric_cols, categorical_cols)
    raw_keys = raw[["dataset", "Variant_ID", "raw_label"]].copy()
    raw_missing = pd.concat([raw_keys, missing_features], axis=1)

    table = add_probability_features(base_preds).merge(
        raw_missing,
        on=["dataset", "Variant_ID"],
        how="left",
        validate="one_to_one",
    )
    if table["raw_label"].isna().any():
        raise ValueError("Base predictions could not be aligned with raw frames.")
    if not (table["raw_label"].astype(int).to_numpy() == table["y_true"].astype(int).to_numpy()).all():
        raise ValueError("Raw labels and base prediction labels are not aligned.")

    prob_cols = [
        "blend_y_prob",
        *SOURCES,
        "source_prob_mean",
        "source_prob_std",
        "source_prob_min",
        "source_prob_max",
        "source_prob_range",
        "source_prob_median",
        "blend_minus_source_mean",
        *[f"{source}_minus_blend" for source in SOURCES],
    ]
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
        "summary_missing_feature_count": len(summary_missing_cols),
        "mask_feature_count": len(mask_cols),
        "prefix_counts": {prefix: len(cols) for prefix, cols in sorted(prefix_cols.items())},
    }
    return table, feature_sets, metadata


def model_specs() -> list[ModelSpec]:
    return [
        ModelSpec(
            "logreg_balanced_summary",
            "probability_summary_missing",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.5,
                    max_iter=3000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ),
        ModelSpec(
            "logreg_l1_balanced_full",
            "probability_full_missing",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.08,
                    penalty="l1",
                    max_iter=3000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ),
        ModelSpec(
            "logreg_l2_full",
            "probability_full_missing",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.15,
                    max_iter=3000,
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ),
        ModelSpec(
            "histgb_summary",
            "probability_summary_missing",
            HistGradientBoostingClassifier(
                max_iter=180,
                learning_rate=0.035,
                max_leaf_nodes=9,
                l2_regularization=0.3,
                random_state=42,
            ),
        ),
        ModelSpec(
            "histgb_full",
            "probability_full_missing",
            HistGradientBoostingClassifier(
                max_iter=140,
                learning_rate=0.03,
                max_leaf_nodes=7,
                l2_regularization=0.8,
                random_state=42,
            ),
        ),
        ModelSpec(
            "extratrees_full_balanced",
            "probability_full_missing",
            ExtraTreesClassifier(
                n_estimators=500,
                max_depth=5,
                min_samples_leaf=4,
                max_features="sqrt",
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]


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
            out = part[["dataset", "fold", "Variant_ID", "y_true", "blend_y_prob"]].copy()
            out["meta_model"] = spec.name
            out["feature_set"] = spec.feature_set
            out["meta_y_prob"] = probs
            spec_parts.append(out)
        parts.append(pd.concat(spec_parts, ignore_index=True))
    return pd.concat(parts, ignore_index=True)


def evaluate_candidates(table: pd.DataFrame, meta_predictions: pd.DataFrame, alphas: list[float]) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    rows: list[dict[str, Any]] = []
    probability_cache: dict[tuple[str, str], np.ndarray] = {}

    for dataset, part in table.groupby("dataset", sort=True):
        y_true = part["y_true"].to_numpy(dtype=int)
        base_prob = part["blend_y_prob"].to_numpy(dtype=float)
        label = "baseline_alpha_0"
        probability_cache[(dataset, label)] = base_prob
        row = score_candidate(dataset, label, {"alpha": 0.0}, y_true, base_prob)
        row.update({"meta_model": "baseline", "feature_set": "base_blend", "alpha": 0.0})
        rows.append(row)

    for (dataset, meta_model, feature_set), part in meta_predictions.groupby(["dataset", "meta_model", "feature_set"], sort=True):
        aligned = table[table["dataset"].eq(dataset)].sort_values(["fold", "Variant_ID"]).copy()
        part = part.sort_values(["fold", "Variant_ID"]).copy()
        if not aligned[["fold", "Variant_ID", "y_true"]].reset_index(drop=True).equals(
            part[["fold", "Variant_ID", "y_true"]].reset_index(drop=True)
        ):
            raise ValueError(f"Meta predictions are not aligned for {dataset}/{meta_model}.")
        y_true = aligned["y_true"].to_numpy(dtype=int)
        base_prob = aligned["blend_y_prob"].to_numpy(dtype=float)
        meta_prob = part["meta_y_prob"].to_numpy(dtype=float)
        for alpha in alphas:
            final_prob = ((1.0 - alpha) * base_prob) + (alpha * meta_prob)
            label = f"{meta_model}|{feature_set}|alpha={alpha:.2f}"
            probability_cache[(dataset, label)] = final_prob
            row = score_candidate(dataset, label, {"alpha": alpha, "meta_model": meta_model}, y_true, final_prob)
            row.update({"meta_model": meta_model, "feature_set": feature_set, "alpha": alpha})
            rows.append(row)

    return pd.DataFrame(rows), probability_cache


def baseline_f1(baseline_run: Path, threshold_policy: str, selection_mode: str) -> float:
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


def selected_predictions(table: pd.DataFrame, selected: pd.DataFrame, probability_cache: dict[tuple[str, str], np.ndarray]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    base_cols = [
        "dataset",
        "fold",
        "Variant_ID",
        "y_true",
        *SOURCES,
        "blend_y_prob",
        "source_prob_mean",
        "source_prob_std",
        "source_prob_range",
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
        final_prob = probability_cache[(dataset, label)]
        out = group[base_cols].copy()
        out = out.rename(columns={"blend_y_prob": "base_blend_y_prob"})
        out["blend_y_prob"] = final_prob
        out["blend"] = label
        out["source_transform"] = "missingness_meta"
        out["meta_model"] = row["meta_model"]
        out["feature_set"] = row["feature_set"]
        out["alpha"] = float(row["alpha"])
        out["best_f1_threshold"] = float(row["best_f1_threshold"])
        out["best_mcc_threshold"] = float(row["best_mcc_threshold"])
        out["blend_y_pred_05"] = (out["blend_y_prob"] >= 0.5).astype(int)
        out["blend_y_pred_best_f1"] = (out["blend_y_prob"] >= row["best_f1_threshold"]).astype(int)
        out["blend_y_pred_best_mcc"] = (out["blend_y_prob"] >= row["best_mcc_threshold"]).astype(int)
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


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

    notes = f"""# Missingness-aware meta ensemble - {run_id}

## Amaç
`{Path(args.base_run).resolve().relative_to(ROOT)}` run'ındaki güçlü blend tahminlerini bozmadan, ikinci katta missingness feature'ları ile FP/FN sınırını düzeltmek.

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

## Baseline Özeti
{markdown_table(format_float(baseline_summary, summary_float_cols))}

## Frontier/Shortlist Özeti
{markdown_table(format_float(frontier_summary, [col for col in frontier_summary.columns if col.startswith("best_")]))}

## Feature Katmanları
- Probability features: base source probabilities, base blend probability, probability dispersion features.
- Summary missingness: total/prefix/numeric/categorical missing counts and rates.
- Full missingness: summary missingness plus raw per-column missing indicators.
- Raw feature count: `{metadata['raw_feature_count']}`.
- Missing mask feature count: `{metadata['mask_feature_count']}`.

## Dosyalar
- `all_meta_candidate_scores.csv`: her dataset/meta-model/alpha adayının OOF metrikleri.
- `meta_model_oof_predictions.csv`: alpha karışımı öncesi fold dışı meta-model olasılıkları.
- `selected_panel_blends.csv`: F1 kısıtı altında seçilen panel adayları.
- `selected_blend_predictions.csv`: seçilen adayların OOF final olasılıkları ve kararları.
- `selected_summary.csv`: macro ve pooled metrik özeti.
- `model_params.json`: kaynak run, feature set ve model parametreleri.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    base_run = Path(args.base_run).resolve()
    baseline_run = Path(args.baseline_run).resolve()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    table, feature_sets, metadata = build_training_table(load_base_predictions(base_run))
    alphas = parse_alpha_grid(args.alpha_grid)
    meta_predictions = crossfit_meta_predictions(table, feature_sets)
    candidate_scores, probability_cache = evaluate_candidates(table, meta_predictions, alphas)

    min_f1 = baseline_f1(baseline_run, args.threshold_policy, args.selection_mode)
    if args.selection_mode == "macro_mcc_constrained":
        selected, frontier_summary = select_macro(candidate_scores, args.threshold_policy, min_f1)
    else:
        selected, frontier_summary = select_pooled(candidate_scores, args.threshold_policy, min_f1, args.topn_per_panel)

    selected_preds = selected_predictions(table, selected, probability_cache)
    selected_summary = summary_rows(selected)
    baseline_summary = pd.read_csv(baseline_run / "selected_summary.csv")

    run_dir.mkdir(parents=True)
    candidate_scores.to_csv(run_dir / "all_meta_candidate_scores.csv", index=False, float_format="%.17g")
    meta_predictions.to_csv(run_dir / "meta_model_oof_predictions.csv", index=False, float_format="%.17g")
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False, float_format="%.17g")
    selected_preds.to_csv(run_dir / "selected_blend_predictions.csv", index=False, float_format="%.17g")
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False, float_format="%.17g")
    frontier_summary.to_csv(run_dir / "frontier_summary.csv", index=False, float_format="%.17g")

    params = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "missingness_aware_meta_ensemble",
        "base_run": str(base_run.relative_to(ROOT)),
        "baseline_run": str(baseline_run.relative_to(ROOT)),
        "threshold_policy": args.threshold_policy,
        "selection_mode": args.selection_mode,
        "min_f1_constraint": min_f1,
        "alpha_grid": alphas,
        "feature_sets": {name: len(cols) for name, cols in feature_sets.items()},
        "metadata": metadata,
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
