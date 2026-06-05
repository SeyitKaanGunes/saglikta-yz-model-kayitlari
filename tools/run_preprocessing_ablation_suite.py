from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold

from optimize_prior_shift_thresholds import (
    ROOT,
    evaluate_thresholds,
    prior_col,
    select_panel_thresholds,
    selected_predictions,
    summarize_selected,
)
from train_catboost_preprocess_experiment import BASE_PARAMS, Preprocessor, fill_validation_missing, load_frames, make_features


DEFAULT_REFERENCE_RUN = ROOT / "ensemble" / "alperen_03.06.2026-21.35"
DEFAULT_VARIANTS = [
    "missing_features",
    "rank_numeric",
    "topk_feature_selection",
    "benign_detector_overlay",
    "benign_oversample",
]
PANEL_CONFIG: dict[str, dict[str, Any]] = {
    "cftr": {
        "preprocessor_variant": "drop_high_missing_row_missing_stats_native",
        "drop_missing_threshold": 0.90,
    },
    "kanser": {
        "preprocessor_variant": "drop_high_missing_native",
        "drop_missing_threshold": 0.90,
    },
    "master": {
        "preprocessor_variant": "rare_cat_drop_high_missing_row_missing_stats_native",
        "drop_missing_threshold": 0.90,
    },
    "pah": {
        "preprocessor_variant": "drop_high_missing_row_missing_stats_native",
        "drop_missing_threshold": 0.90,
    },
}


@dataclass(frozen=True)
class TrainedVariant:
    predictions: pd.DataFrame
    fold_summary: pd.DataFrame
    threshold_frontier: pd.DataFrame
    selected_thresholds: pd.DataFrame
    selected_summary: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run fold-safe preprocessing ablations against the current 21.35 operating point. "
            "The suite is for screening; it does not overwrite current default models."
        )
    )
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--reference-run", default=str(DEFAULT_REFERENCE_RUN))
    parser.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    parser.add_argument("--panels", default="all", help="Comma-separated panel names or all.")
    parser.add_argument("--primary-prior", type=float, default=0.80)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--rank-feature-limit", type=int, default=160)
    parser.add_argument("--missing-feature-limit", type=int, default=160)
    parser.add_argument("--top-k", type=int, default=160)
    parser.add_argument("--benign-overlay-weight", type=float, default=0.15)
    parser.add_argument(
        "--benign-oversample-factor",
        type=float,
        default=2.0,
        help="Fold-local benign row multiplier for the benign_oversample variant. 2.0 adds one sampled copy per benign row.",
    )
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_name_list(value: str, valid_names: list[str]) -> list[str]:
    if value.strip().lower() == "all":
        return valid_names
    requested = [item.strip().lower() for item in value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(valid_names))
    if unknown:
        raise ValueError(f"Unknown names: {unknown}. Valid names: {valid_names}")
    return requested


def add_rank_numeric_features(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    selected_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_out = X_train.copy()
    valid_out = X_valid.copy()
    cols = selected_cols or [col for col in X_train.columns if pd.api.types.is_numeric_dtype(X_train[col])]

    for col in cols:
        if col not in X_train.columns or col not in X_valid.columns:
            continue
        train_series = pd.to_numeric(X_train[col], errors="coerce")
        valid_series = pd.to_numeric(X_valid[col], errors="coerce")
        non_missing = train_series.dropna().to_numpy(dtype=float)
        if len(non_missing) == 0:
            continue
        sorted_values = np.sort(non_missing)

        train_rank = train_series.rank(method="average", pct=True)
        valid_rank = pd.Series(np.nan, index=X_valid.index, dtype=float)
        valid_values = valid_series.dropna()
        if not valid_values.empty:
            ranks = np.searchsorted(sorted_values, valid_values.to_numpy(dtype=float), side="right") / len(sorted_values)
            valid_rank.loc[valid_values.index] = np.clip(ranks, 0.0, 1.0)

        train_out[f"{col}__rank"] = train_rank.astype(float)
        valid_out[f"{col}__rank"] = valid_rank.astype(float)

    return train_out, valid_out


def selected_rank_columns(X_train: pd.DataFrame, limit: int) -> list[str]:
    numeric_cols = [col for col in X_train.columns if pd.api.types.is_numeric_dtype(X_train[col])]
    scores: list[tuple[float, str]] = []
    for col in numeric_cols:
        series = pd.to_numeric(X_train[col], errors="coerce")
        non_missing = float(series.notna().mean())
        unique = float(series.nunique(dropna=True))
        if unique <= 2:
            continue
        scores.append((non_missing * math.log1p(unique), col))
    scores.sort(reverse=True)
    return [col for _, col in scores[:limit]]


def add_missing_features(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    selected_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_feature_blocks: dict[str, pd.Series] = {}
    valid_feature_blocks: dict[str, pd.Series] = {}

    for prefix in ["AL_", "CAT_", "EK_", "AA_"]:
        cols = [col for col in X_train.columns if col.startswith(prefix)]
        if not cols:
            continue
        label = prefix.rstrip("_").lower()
        train_missing = X_train[cols].isna()
        valid_missing = X_valid[cols].isna()
        train_feature_blocks[f"missing_profile__{label}_count"] = train_missing.sum(axis=1).astype(float)
        train_feature_blocks[f"missing_profile__{label}_rate"] = train_missing.mean(axis=1).astype(float)
        valid_feature_blocks[f"missing_profile__{label}_count"] = valid_missing.sum(axis=1).astype(float)
        valid_feature_blocks[f"missing_profile__{label}_rate"] = valid_missing.mean(axis=1).astype(float)

    for col in selected_cols:
        train_feature_blocks[f"missing_flag__{col}"] = X_train[col].isna().astype(float)
        valid_feature_blocks[f"missing_flag__{col}"] = X_valid[col].isna().astype(float)

    if not train_feature_blocks:
        return X_train.copy(), X_valid.copy()

    train_out = pd.concat([X_train.copy(), pd.DataFrame(train_feature_blocks, index=X_train.index)], axis=1)
    valid_out = pd.concat([X_valid.copy(), pd.DataFrame(valid_feature_blocks, index=X_valid.index)], axis=1)
    return train_out, valid_out


def selected_missing_columns(X_train: pd.DataFrame, limit: int) -> list[str]:
    missing_rates = X_train.isna().mean()
    candidates = missing_rates[(missing_rates >= 0.01) & (missing_rates <= 0.99)]
    candidates = candidates.sort_values(ascending=False)
    return candidates.index.astype(str).tolist()[:limit]


def select_topk_features(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    cat_cols: list[str],
    top_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    categorical = set(cat_cols)
    numeric_cols = [col for col in X_train.columns if col not in categorical]
    y_series = pd.Series(y_train, index=X_train.index).astype(float)
    scores: list[tuple[float, str]] = []

    for col in numeric_cols:
        series = pd.to_numeric(X_train[col], errors="coerce")
        if series.notna().sum() < 3 or series.nunique(dropna=True) <= 1:
            continue
        filled = series.fillna(float(series.median()))
        corr = filled.corr(y_series)
        if pd.isna(corr):
            continue
        scores.append((abs(float(corr)), col))

    scores.sort(reverse=True)
    selected_numeric = [col for _, col in scores[:top_k]]
    selected_cols = [col for col in X_train.columns if col in selected_numeric or col in categorical]
    if not selected_cols:
        selected_cols = list(X_train.columns)
    selected_cat_cols = [col for col in cat_cols if col in selected_cols]
    return X_train[selected_cols].copy(), X_valid[selected_cols].copy(), selected_cat_cols, selected_cols


def encode_for_tree(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    categorical = set(cat_cols)
    train_out = pd.DataFrame(index=X_train.index)
    valid_out = pd.DataFrame(index=X_valid.index)

    for col in X_train.columns:
        if col in categorical or X_train[col].dtype == "object":
            train_values = X_train[col].astype("object").where(X_train[col].notna(), "__NA__").astype(str)
            valid_values = X_valid[col].astype("object").where(X_valid[col].notna(), "__NA__").astype(str)
            categories = {value: idx for idx, value in enumerate(train_values.drop_duplicates().tolist())}
            train_out[col] = train_values.map(categories).fillna(-1).astype(float)
            valid_out[col] = valid_values.map(categories).fillna(-1).astype(float)
        else:
            train_series = pd.to_numeric(X_train[col], errors="coerce")
            valid_series = pd.to_numeric(X_valid[col], errors="coerce")
            fill_value = float(train_series.median()) if train_series.notna().any() else 0.0
            train_out[col] = train_series.fillna(fill_value).astype(float)
            valid_out[col] = valid_series.fillna(fill_value).astype(float)
    return train_out, valid_out


def benign_overlay_prob(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    cat_cols: list[str],
    base_prob: np.ndarray,
    seed: int,
    weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    benign_y = 1 - y_train.astype(int)
    if len(np.unique(benign_y)) < 2:
        return base_prob, np.zeros_like(base_prob)

    tree_train, tree_valid = encode_for_tree(X_train, X_valid, cat_cols)
    detector = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=7,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    detector.fit(tree_train, benign_y)
    class_index = list(detector.classes_).index(1)
    benign_prob = detector.predict_proba(tree_valid)[:, class_index]
    adjusted_prob = ((1.0 - weight) * base_prob) + (weight * (1.0 - benign_prob))
    return np.clip(adjusted_prob, 0.0, 1.0), benign_prob


def benign_oversample_training(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    factor: float,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    if factor <= 1.0:
        return X_train.copy(), y_train.copy()
    benign_positions = np.flatnonzero(y_train.astype(int) == 0)
    if len(benign_positions) == 0:
        return X_train.copy(), y_train.copy()

    extra_count = int(round(len(benign_positions) * (factor - 1.0)))
    if extra_count <= 0:
        return X_train.copy(), y_train.copy()

    rng = np.random.default_rng(seed)
    extra_positions = rng.choice(benign_positions, size=extra_count, replace=True)
    take_positions = np.concatenate([np.arange(len(y_train)), extra_positions])
    return X_train.iloc[take_positions].reset_index(drop=True), y_train[take_positions]


def catboost_params(iterations: int, seed: int) -> dict[str, Any]:
    params = dict(BASE_PARAMS)
    params["iterations"] = iterations
    params["random_seed"] = seed
    return params


def train_panel_variant(
    panel: str,
    df: pd.DataFrame,
    variant: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = PANEL_CONFIG[panel]
    X_raw, y = make_features(df)
    min_class_count = int(pd.Series(y).value_counts().min())
    n_splits = min(args.folds, min_class_count)
    if n_splits < 2:
        raise ValueError(f"Panel {panel} does not have enough examples for CV.")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
    predictions: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X_raw, y), start=1):
        X_train_raw = X_raw.iloc[train_idx].copy()
        X_valid_raw = fill_validation_missing(X_raw.iloc[valid_idx].copy(), X_train_raw, "observed")

        if variant == "missing_features":
            missing_cols = selected_missing_columns(X_train_raw, args.missing_feature_limit)
            X_train_raw, X_valid_raw = add_missing_features(X_train_raw, X_valid_raw, missing_cols)
        elif variant == "rank_numeric":
            rank_cols = selected_rank_columns(X_train_raw, args.rank_feature_limit)
            X_train_raw, X_valid_raw = add_rank_numeric_features(X_train_raw, X_valid_raw, rank_cols)

        preprocessor = Preprocessor(
            variant=config["preprocessor_variant"],
            drop_missing_threshold=float(config["drop_missing_threshold"]),
        ).fit(X_train_raw)
        X_train, cat_cols = preprocessor.transform(X_train_raw)
        X_valid, _ = preprocessor.transform(X_valid_raw)
        selected_cols: list[str] | None = None
        y_train_fold = y[train_idx].copy()

        if variant == "topk_feature_selection":
            X_train, X_valid, cat_cols, selected_cols = select_topk_features(
                X_train,
                y_train_fold,
                X_valid,
                cat_cols,
                args.top_k,
            )

        if variant == "benign_oversample":
            X_train, y_train_fold = benign_oversample_training(
                X_train,
                y_train_fold,
                factor=args.benign_oversample_factor,
                seed=args.seed + fold,
            )

        cat_idx = [X_train.columns.get_loc(col) for col in cat_cols]
        params = catboost_params(args.iterations, args.seed + fold)
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train_fold, cat_features=cat_idx)
        y_prob = model.predict_proba(X_valid)[:, 1]
        benign_prob = np.full_like(y_prob, np.nan, dtype=float)

        if variant == "benign_detector_overlay":
            y_prob, benign_prob = benign_overlay_prob(
                X_train,
                y_train_fold,
                X_valid,
                cat_cols,
                y_prob,
                seed=args.seed + fold,
                weight=args.benign_overlay_weight,
            )

        predictions.append(
            pd.DataFrame(
                {
                    "dataset": panel,
                    "fold": fold,
                    "Variant_ID": df.iloc[valid_idx]["Variant_ID"].to_numpy(),
                    "y_true": y[valid_idx],
                    "y_prob": y_prob,
                    "benign_detector_prob": benign_prob,
                }
            )
        )
        fold_rows.append(
            {
                "variant": variant,
                "panel": panel,
                "fold": fold,
                "n_train": int(len(train_idx)),
                "n_effective_train": int(len(y_train_fold)),
                "n_valid": int(len(valid_idx)),
                "raw_feature_count": int(X_raw.shape[1]),
                "feature_count": int(X_train.shape[1]),
                "categorical_feature_count": int(len(cat_cols)),
                "topk_selected_count": int(len(selected_cols)) if selected_cols is not None else 0,
                "train_benign_count": int((y[train_idx] == 0).sum()),
                "train_pathogenic_count": int((y[train_idx] == 1).sum()),
            }
        )

    return pd.concat(predictions, ignore_index=True), pd.DataFrame(fold_rows)


def summarize_oof_predictions(
    predictions: pd.DataFrame,
    priors: list[float],
    primary_prior: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred = predictions.copy()
    pred["blend_y_prob"] = pred["y_prob"].astype(float)
    pred["selected_threshold"] = 0.5
    threshold_frontier = evaluate_thresholds(pred, priors)
    selected_rows = select_panel_thresholds(
        threshold_frontier,
        pred,
        primary_prior=primary_prior,
        max_expected_f1_drop=0.005,
        max_observed_f1_drop=0.005,
        max_recall_drop=0.030,
        min_recall=0.90,
    )
    selected_pred = selected_predictions(pred, selected_rows)
    summary = summarize_selected(selected_pred, priors)
    return selected_pred, threshold_frontier, selected_rows, summary


def train_variant(
    frames: dict[str, pd.DataFrame],
    panels: list[str],
    variant: str,
    args: argparse.Namespace,
    priors: list[float],
) -> TrainedVariant:
    panel_predictions: list[pd.DataFrame] = []
    fold_summaries: list[pd.DataFrame] = []
    for panel in panels:
        pred, folds = train_panel_variant(panel, frames[panel], variant, args)
        panel_predictions.append(pred)
        fold_summaries.append(folds)
        print(f"  {variant}: {panel} done ({len(pred)} OOF rows)")

    raw_pred = pd.concat(panel_predictions, ignore_index=True)
    selected_pred, threshold_frontier, selected_rows, summary = summarize_oof_predictions(
        raw_pred,
        priors,
        primary_prior=args.primary_prior,
    )
    for df in [selected_pred, threshold_frontier, selected_rows, summary]:
        df.insert(0, "variant", variant)
    return TrainedVariant(
        predictions=selected_pred,
        fold_summary=pd.concat(fold_summaries, ignore_index=True),
        threshold_frontier=threshold_frontier,
        selected_thresholds=selected_rows,
        selected_summary=summary,
    )


def load_reference_summary(reference_run: Path, priors: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions_path = reference_run / "selected_blend_predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing reference predictions: {predictions_path}")
    pred = pd.read_csv(predictions_path)
    required = {"dataset", "fold", "Variant_ID", "y_true", "blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred"}
    missing = required - set(pred.columns)
    if missing:
        raise ValueError(f"Reference predictions missing columns: {sorted(missing)}")
    summary = summarize_selected(pred, priors)
    pred = pred.copy()
    summary.insert(0, "variant", "baseline_21_35")
    pred.insert(0, "variant", "baseline_21_35")
    return pred, summary


def choose_pah_decision(panel_metrics: pd.DataFrame) -> dict[str, Any]:
    df = panel_metrics.copy()
    if "panel" not in df.columns:
        df["panel"] = df.get("scope", "")
    pah = df[df["panel"].eq("pah")].copy()
    if pah.empty:
        raise ValueError("PAH row is missing from panel metrics.")
    baseline_rows = pah[pah["variant"].eq("baseline_21_35")]
    if baseline_rows.empty:
        raise ValueError("baseline_21_35 row is missing from PAH metrics.")
    baseline = baseline_rows.iloc[0]
    non_baseline = pah[~pah["variant"].eq("baseline_21_35")].copy()

    primary = non_baseline[
        (non_baseline["fn"] <= int(baseline["fn"]) + 1)
        & (non_baseline["f1_prior_80"] >= float(baseline["f1_prior_80"]))
        & (non_baseline["mcc_prior_80"] > float(baseline["mcc_prior_80"]))
        & (non_baseline["specificity"] > float(baseline["specificity"]))
    ].copy()
    specificity = non_baseline[
        (non_baseline["specificity"] > float(baseline["specificity"]))
        & (non_baseline["f1_prior_80"] >= float(baseline["f1_prior_80"]) - 0.005)
    ].copy()

    def sort_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
        return candidates.sort_values(
            ["f1_prior_80", "mcc_prior_80", "specificity", "fn", "fp"],
            ascending=[False, False, False, True, True],
        )

    if not primary.empty:
        selected = sort_candidates(primary).iloc[0]
        recommendation = "promote_preprocessing_candidate"
        recall_safe_default = str(selected["variant"])
    else:
        selected = baseline
        recommendation = "keep_21_35_as_default"
        recall_safe_default = "baseline_21_35"

    if not specificity.empty:
        alternative = sort_candidates(specificity).iloc[0]
        specificity_alt = str(alternative["variant"])
    else:
        alternative = selected
        specificity_alt = str(selected["variant"])

    return {
        "recommendation": recommendation,
        "recall_safe_default": recall_safe_default,
        "specificity_heavy_alternative": specificity_alt,
        "baseline_fn": int(baseline["fn"]),
        "baseline_fp": int(baseline["fp"]),
        "selected_fn": int(selected["fn"]),
        "selected_fp": int(selected["fp"]),
        "alternative_fn": int(alternative["fn"]),
        "alternative_fp": int(alternative["fp"]),
    }


def build_comparison(panel_metrics: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "f1",
        "mcc",
        "precision",
        "recall",
        "specificity",
        "f1_prior_80",
        "mcc_prior_80",
        "precision_prior_80",
        "roc_auc",
        "pr_auc",
        "fp",
        "fn",
    ]
    base = panel_metrics[panel_metrics["variant"].eq("baseline_21_35")][["scope", *metric_cols]]
    base = base.rename(columns={col: f"{col}_baseline_21_35" for col in metric_cols})
    out = panel_metrics.merge(base, on="scope", how="left")
    for col in metric_cols:
        out[f"{col}_delta_vs_21_35"] = out[col] - out[f"{col}_baseline_21_35"]
    return out


def write_notes(
    output_dir: Path,
    variants: list[str],
    reference_run: Path,
    panel_metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    decision: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    macro = comparison[comparison["scope"].eq("macro_equal_panel")].copy()
    pah = comparison[comparison["scope"].eq("pah")].copy()
    display_cols = [
        "variant",
        "f1_prior_80",
        "mcc_prior_80",
        "specificity",
        "recall",
        "fp",
        "fn",
        "f1_prior_80_delta_vs_21_35",
        "mcc_prior_80_delta_vs_21_35",
        "specificity_delta_vs_21_35",
    ]

    def table(df: pd.DataFrame, cols: list[str]) -> str:
        view = df[cols].copy()
        for col in view.columns:
            if pd.api.types.is_float_dtype(view[col]):
                view[col] = view[col].map(lambda x: f"{x:.6f}")
        return view.to_markdown(index=False)

    lines = [
        f"# Preprocessing Ablation Suite - {output_dir.name}",
        "",
        "## Scope",
        "",
        f"- Reference run: `{reference_run.relative_to(ROOT)}`",
        f"- Screened variants: `{', '.join(variants)}`",
        f"- Primary prior: `{args.primary_prior:.2f}` positive class",
        f"- CV: stratified `{args.folds}` folds, seed `{args.seed}`, CatBoost iterations `{args.iterations}`",
        "- Decision rule: PAH default can change only if FN stays within `baseline + 1` and F1@80/MCC@80/specificity improve together.",
        "",
        "## Decision",
        "",
        f"- Recommendation: `{decision['recommendation']}`",
        f"- Recall-safe default: `{decision['recall_safe_default']}`",
        f"- Specificity-heavy alternative: `{decision['specificity_heavy_alternative']}`",
        f"- PAH baseline FP/FN: `{decision['baseline_fp']}/{decision['baseline_fn']}`",
        f"- Selected FP/FN: `{decision['selected_fp']}/{decision['selected_fn']}`",
        f"- Alternative FP/FN: `{decision['alternative_fp']}/{decision['alternative_fn']}`",
        "",
        "## PAH Comparison",
        "",
        table(pah.sort_values("variant"), display_cols),
        "",
        "## Macro Comparison",
        "",
        table(macro.sort_values("variant"), display_cols),
        "",
        "## Interpretation",
        "",
        "This is a screening run, not a default model replacement. A preprocessing candidate must beat the current operating point under the PAH FN guardrail before being promoted.",
        "",
    ]
    (output_dir / "experiment_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    valid_variants = DEFAULT_VARIANTS
    variants = parse_name_list(args.variants, valid_variants)
    frames = load_frames()
    panels = parse_name_list(args.panels, sorted(PANEL_CONFIG))
    missing_panels = sorted(set(panels) - set(frames))
    if missing_panels:
        raise ValueError(f"Missing train frames for panels: {missing_panels}")

    priors = parse_float_list(args.priors)
    if args.primary_prior not in priors:
        priors = sorted(set([*priors, args.primary_prior]))

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    output_dir = ROOT / "analysis" / f"{safe_slug(args.github_login)}_{timestamp}_preprocessing_ablation"
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    reference_run = Path(args.reference_run).resolve()
    reference_predictions, reference_summary = load_reference_summary(reference_run, priors)

    all_predictions = [reference_predictions]
    all_summaries = [reference_summary]
    all_fold_rows: list[pd.DataFrame] = []
    all_thresholds: list[pd.DataFrame] = []
    all_selected_thresholds: list[pd.DataFrame] = []

    for variant in variants:
        print(f"Running variant: {variant}")
        trained = train_variant(frames, panels, variant, args, priors)
        all_predictions.append(trained.predictions)
        all_summaries.append(trained.selected_summary)
        all_fold_rows.append(trained.fold_summary)
        all_thresholds.append(trained.threshold_frontier)
        all_selected_thresholds.append(trained.selected_thresholds)

    panel_metrics = pd.concat(all_summaries, ignore_index=True)
    panel_metrics["panel"] = panel_metrics["scope"]
    comparison = build_comparison(panel_metrics)
    decision = choose_pah_decision(panel_metrics)

    pd.concat(all_predictions, ignore_index=True).to_csv(output_dir / "ablation_cv_predictions.csv", index=False)
    if all_fold_rows:
        pd.concat(all_fold_rows, ignore_index=True).to_csv(output_dir / "ablation_fold_summary.csv", index=False)
    if all_thresholds:
        pd.concat(all_thresholds, ignore_index=True).to_csv(output_dir / "ablation_threshold_frontier.csv", index=False)
    if all_selected_thresholds:
        pd.concat(all_selected_thresholds, ignore_index=True).to_csv(output_dir / "ablation_selected_thresholds.csv", index=False)
    panel_metrics.to_csv(output_dir / "ablation_panel_metrics.csv", index=False)
    panel_metrics.to_csv(output_dir / "results_summary.csv", index=False)
    comparison.to_csv(output_dir / "ablation_comparison_to_21_35.csv", index=False)

    macro = comparison[comparison["scope"].isin(["macro_equal_panel", "pooled_all_rows"])].copy()
    macro.to_csv(output_dir / "ablation_macro_summary.csv", index=False)

    params = {
        "run_type": "preprocessing_ablation_suite",
        "reference_run": str(reference_run.relative_to(ROOT)) if reference_run.is_relative_to(ROOT) else str(reference_run),
        "variants": variants,
        "panels": panels,
        "primary_prior": args.primary_prior,
        "priors": priors,
        "seed": args.seed,
        "folds": args.folds,
        "iterations": args.iterations,
        "rank_feature_limit": args.rank_feature_limit,
        "missing_feature_limit": args.missing_feature_limit,
        "top_k": args.top_k,
        "benign_overlay_weight": args.benign_overlay_weight,
        "benign_oversample_factor": args.benign_oversample_factor,
        "decision": decision,
    }
    params_json = json.dumps(params, indent=2)
    (output_dir / "model_params.json").write_text(params_json, encoding="utf-8")
    (output_dir / "ablation_decision_summary.json").write_text(params_json, encoding="utf-8")
    write_notes(output_dir, variants, reference_run, panel_metrics, comparison, decision, args)

    print(f"Wrote preprocessing ablation suite: {output_dir}")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
