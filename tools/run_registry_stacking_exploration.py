from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from optimize_prior_shift_thresholds import (
    ROOT,
    expected_metrics,
    metric_row,
    metrics_from_counts,
    prior_col,
    summarize_selected,
    threshold_grid,
)


PANELS = ["cftr", "kanser", "master", "pah"]
KEY_COLS = ["dataset", "fold", "Variant_ID", "y_true"]
DEFAULT_REFERENCE_RUN = ROOT / "ensemble" / "alperen_04.06.2026-22.25_second_order_kanser_overlay"
PRIMARY_PRIOR = 0.80
SOURCE_FILENAMES = {"selected_blend_predictions.csv", "cv_predictions.csv", "meta_model_oof_predictions.csv"}
EXACT_PROB_COLS = {
    "blend_y_prob",
    "y_prob",
    "meta_y_prob",
    "base_y_prob",
    "base_blend_y_prob",
    "stacking_y_prob",
    "base_base_blend_y_prob",
}
PROFILE_TOKENS = ("missing_", "source_prob_", "seed_prob_", "base_margin", "base_abs_margin")
PROBABILITY_TOKENS = (
    "catboost",
    "xgboost",
    "extratrees",
    "randomforest",
    "ensemble",
    "ens_",
)
EXCLUDED_COL_TOKENS = (
    "threshold",
    "y_pred",
    "pred_",
    "prediction",
    "label",
    "config",
    "model",
    "strategy",
    "policy",
    "selection",
    "objective",
    "weights",
    "json",
    "fold",
)
REFERENCE_CANDIDATE = "reference_current"


@dataclass(frozen=True)
class SourceFrame:
    source_id: str
    path: Path
    frame: pd.DataFrame
    feature_cols: list[str]


@dataclass(frozen=True)
class MetaConfig:
    model: str
    feature_mode: str
    sample_weight: str
    params: dict[str, Any]

    @property
    def label(self) -> str:
        params = "_".join(f"{key}-{value}" for key, value in sorted(self.params.items()))
        return f"{self.model}__{self.feature_mode}__{self.sample_weight}__{params}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Discover OOF prediction sources across the model registry and run fold-safe "
            "panel-local meta-stacking exploration against the current best reference."
        )
    )
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--reference-run", default=str(DEFAULT_REFERENCE_RUN))
    parser.add_argument("--primary-prior", type=float, default=PRIMARY_PRIOR)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument("--include-analysis", action="store_true", help="Include analysis/* prediction files.")
    parser.add_argument("--include-profile-features", action="store_true", help="Include missingness/source profile columns when available.")
    parser.add_argument("--max-sources", type=int, default=0, help="Optional cap after deterministic discovery order; 0 means no cap.")
    parser.add_argument("--max-configs-per-panel", type=int, default=0, help="Optional deterministic cap on meta configs; 0 means no cap.")
    parser.add_argument("--max-fn-delta-per-panel", type=int, default=8, help="Maximum allowed FN increase for promoted panel candidates.")
    parser.add_argument("--models", default="logreg,hgb", help="Comma-separated model families: logreg,hgb,extra.")
    parser.add_argument(
        "--selection-mode",
        default="panel_independent",
        choices=["panel_independent", "global_constrained"],
        help="Panel-independent selection or global combination search under total FN constraints.",
    )
    parser.add_argument("--global-max-fn-delta", type=int, default=0, help="Maximum total FN increase in global_constrained mode.")
    parser.add_argument("--global-topn-per-panel", type=int, default=80, help="Candidate cap per panel in global_constrained mode.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--exclude-pattern", default="", help="Regex applied to relative prediction file path.")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_models(value: str) -> list[str]:
    models = [item.strip().lower() for item in value.split(",") if item.strip()]
    valid = {"logreg", "hgb", "extra"}
    unknown = sorted(set(models) - valid)
    if unknown:
        raise ValueError(f"Unknown model families: {unknown}. Valid: {sorted(valid)}")
    return models


def prediction_files(include_analysis: bool, exclude_pattern: str) -> list[Path]:
    roots = ["ensemble", "stacking", "catboost", "xgboost", "extratrees", "randomforest"]
    if include_analysis:
        roots.append("analysis")
    pattern = re.compile(exclude_pattern) if exclude_pattern else None
    files: list[Path] = []
    for root_name in roots:
        root = ROOT / root_name
        if not root.exists():
            continue
        for path in root.rglob("*.csv"):
            if path.name not in SOURCE_FILENAMES:
                continue
            rel = str(path.relative_to(ROOT)).replace("\\", "/")
            if pattern and pattern.search(rel):
                continue
            files.append(path)
    return sorted(files, key=lambda path: str(path.relative_to(ROOT)).replace("\\", "/"))


def source_id(path: Path) -> str:
    parent = str(path.parent.relative_to(ROOT)).replace("\\", "/")
    return f"{parent}/{path.stem}"


def feature_name(source: str, column: str) -> str:
    value = f"{source}__{column}".lower()
    value = re.sub(r"[^a-z0-9_./-]+", "_", value)
    value = value.replace("/", "__").replace("-", "_").replace(".", "_")
    value = re.sub(r"_+", "_", value).strip("_")
    return value


def is_numeric_01(series: pd.Series) -> bool:
    values = pd.to_numeric(series, errors="coerce")
    if values.notna().sum() == 0:
        return False
    return bool(values.min(skipna=True) >= -1e-9 and values.max(skipna=True) <= 1.0 + 1e-9)


def candidate_feature_columns(df: pd.DataFrame, include_profile: bool) -> list[str]:
    cols: list[str] = []
    for col in df.columns:
        lower = col.lower()
        if col in KEY_COLS or col == "y_true":
            continue
        if any(token in lower for token in EXCLUDED_COL_TOKENS):
            continue
        if not is_numeric_01(df[col]):
            continue
        include = col in EXACT_PROB_COLS
        include = include or lower.startswith("y_prob_seed_") or lower.endswith("_prob")
        include = include or any(token in lower for token in PROBABILITY_TOKENS)
        include = include or (include_profile and any(token in lower for token in PROFILE_TOKENS))
        if not include:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if values.nunique(dropna=True) <= 2 and not lower.endswith("_prob"):
            continue
        cols.append(col)
    return cols


def load_source_frame(path: Path, include_profile: bool) -> SourceFrame | None:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    required = set(KEY_COLS)
    if not required.issubset(df.columns):
        return None
    df = df.copy()
    df["dataset"] = df["dataset"].astype(str).str.lower()
    df = df[df["dataset"].isin(PANELS)].copy()
    if df.empty:
        return None
    df["y_true"] = pd.to_numeric(df["y_true"], errors="coerce").astype("Int64")
    if df["y_true"].isna().any():
        return None
    df["y_true"] = df["y_true"].astype(int)
    if df.duplicated(KEY_COLS).any():
        return None
    cols = candidate_feature_columns(df, include_profile)
    if not cols:
        return None
    source = source_id(path)
    keep = KEY_COLS + cols
    out = df[keep].copy()
    renamed: dict[str, str] = {}
    seen: set[str] = set()
    for col in cols:
        name = feature_name(source, col)
        suffix = 2
        base = name
        while name in seen:
            name = f"{base}_{suffix}"
            suffix += 1
        seen.add(name)
        renamed[col] = name
    out = out.rename(columns=renamed)
    feature_cols = [renamed[col] for col in cols]
    for col in feature_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").clip(0.0, 1.0)
    out = out.sort_values(KEY_COLS).reset_index(drop=True)
    return SourceFrame(source, path, out, feature_cols)


def threshold_column(df: pd.DataFrame) -> str:
    for col in ["prior_aware_threshold", "selected_threshold", "best_mcc_threshold", "best_f1_threshold", "best_threshold"]:
        if col in df.columns:
            return col
    raise ValueError("Reference predictions have no usable threshold column.")


def load_reference(reference_run: Path) -> pd.DataFrame:
    path = reference_run / "selected_blend_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing reference predictions: {path}")
    df = pd.read_csv(path)
    required = {*KEY_COLS, "blend_y_prob"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    th_col = threshold_column(df)
    out = df[KEY_COLS + ["blend_y_prob", th_col]].copy()
    out = out.rename(columns={"blend_y_prob": "reference_prob", th_col: "reference_threshold"})
    out["dataset"] = out["dataset"].astype(str).str.lower()
    out["y_true"] = out["y_true"].astype(int)
    out["reference_prob"] = pd.to_numeric(out["reference_prob"], errors="coerce").clip(0.0, 1.0)
    out["reference_threshold"] = pd.to_numeric(out["reference_threshold"], errors="coerce").fillna(0.5).clip(0.0, 1.0)
    out["reference_y_pred"] = (out["reference_prob"] >= out["reference_threshold"]).astype(int)
    return out.sort_values(KEY_COLS).reset_index(drop=True)


def dedupe_feature_matrix(df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    kept: list[str] = []
    signatures: set[tuple[float, ...]] = set()
    for col in feature_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any() or values.nunique(dropna=True) <= 1:
            continue
        signature = tuple(np.round(values.to_numpy(dtype=float), 10))
        if signature in signatures:
            continue
        signatures.add(signature)
        kept.append(col)
    return kept


def build_panel_frame(panel: str, reference: pd.DataFrame, sources: list[SourceFrame]) -> tuple[pd.DataFrame, list[str], list[dict[str, Any]]]:
    base = reference[reference["dataset"].eq(panel)].copy().reset_index(drop=True)
    if base.empty:
        raise ValueError(f"Reference has no rows for panel: {panel}")
    frame = base[KEY_COLS + ["reference_prob", "reference_threshold", "reference_y_pred"]].copy()
    feature_cols = ["reference_prob"]
    manifest_rows: list[dict[str, Any]] = [
        {"panel": panel, "source_id": REFERENCE_CANDIDATE, "path": "reference", "feature_count": 1, "status": "included"}
    ]

    keys = KEY_COLS
    for source in sources:
        panel_source = source.frame[source.frame["dataset"].eq(panel)].copy()
        if panel_source.empty:
            manifest_rows.append(
                {
                    "panel": panel,
                    "source_id": source.source_id,
                    "path": str(source.path.relative_to(ROOT)),
                    "feature_count": 0,
                    "status": "missing_panel",
                }
            )
            continue
        merged = frame[keys].merge(panel_source, on=keys, how="left", validate="one_to_one")
        usable = [col for col in source.feature_cols if col in merged.columns and not merged[col].isna().any()]
        if not usable:
            manifest_rows.append(
                {
                    "panel": panel,
                    "source_id": source.source_id,
                    "path": str(source.path.relative_to(ROOT)),
                    "feature_count": 0,
                    "status": "incomplete_alignment",
                }
            )
            continue
        for col in usable:
            frame[col] = merged[col].to_numpy(dtype=float)
        feature_cols.extend(usable)
        manifest_rows.append(
            {
                "panel": panel,
                "source_id": source.source_id,
                "path": str(source.path.relative_to(ROOT)),
                "feature_count": len(usable),
                "status": "included",
            }
        )

    feature_cols = dedupe_feature_matrix(frame, feature_cols)
    feature_block = frame[feature_cols].astype(float)
    frame["source_prob_mean"] = feature_block.mean(axis=1)
    frame["source_prob_std"] = feature_block.std(axis=1).fillna(0.0)
    frame["source_prob_min"] = feature_block.min(axis=1)
    frame["source_prob_max"] = feature_block.max(axis=1)
    frame["source_prob_median"] = feature_block.median(axis=1)
    frame["source_prob_q25"] = feature_block.quantile(0.25, axis=1)
    frame["source_prob_q75"] = feature_block.quantile(0.75, axis=1)
    frame["reference_margin"] = frame["reference_prob"] - frame["reference_threshold"]
    frame["reference_abs_margin"] = frame["reference_margin"].abs()
    profile_cols = [
        "source_prob_mean",
        "source_prob_std",
        "source_prob_min",
        "source_prob_max",
        "source_prob_median",
        "source_prob_q25",
        "source_prob_q75",
        "reference_margin",
        "reference_abs_margin",
    ]
    feature_cols = [*feature_cols, *profile_cols]
    return frame, feature_cols, manifest_rows


def clipped_logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def make_features(df: pd.DataFrame, feature_cols: list[str], mode: str) -> np.ndarray:
    raw = df[feature_cols].to_numpy(dtype=float)
    if mode == "raw":
        return raw
    if mode == "rank":
        ranks = pd.DataFrame(raw).rank(method="average", pct=True).to_numpy(dtype=float)
        return ranks
    if mode == "logit":
        bounded = np.clip(raw, 0.0, 1.0)
        return np.column_stack([raw, clipped_logit(bounded)])
    if mode == "rank_logit":
        ranks = pd.DataFrame(raw).rank(method="average", pct=True).to_numpy(dtype=float)
        return np.column_stack([ranks, clipped_logit(np.clip(raw, 0.0, 1.0))])
    raise ValueError(f"Unknown feature mode: {mode}")


def config_grid(model_families: list[str], random_state: int) -> list[MetaConfig]:
    configs: list[MetaConfig] = []
    feature_modes = ["raw", "rank", "logit", "rank_logit"]
    if "logreg" in model_families:
        for mode in feature_modes:
            for sample_weight in ["none", "balanced"]:
                for c_value in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
                    configs.append(
                        MetaConfig(
                            model="logreg",
                            feature_mode=mode,
                            sample_weight=sample_weight,
                            params={"C": c_value, "random_state": random_state},
                        )
                    )
    if "hgb" in model_families:
        for mode in ["raw", "rank"]:
            for sample_weight in ["none", "balanced"]:
                for lr in [0.03, 0.06, 0.10]:
                    for leaves in [3, 7, 15]:
                        configs.append(
                            MetaConfig(
                                model="hgb",
                                feature_mode=mode,
                                sample_weight=sample_weight,
                                params={
                                    "learning_rate": lr,
                                    "max_leaf_nodes": leaves,
                                    "max_iter": 120,
                                    "l2_regularization": 0.05,
                                    "random_state": random_state,
                                },
                            )
                        )
    if "extra" in model_families:
        for mode in ["raw", "rank"]:
            for sample_weight in ["none", "balanced"]:
                for depth in [2, 3, 4, 6]:
                    for leaf in [3, 6, 12]:
                        configs.append(
                            MetaConfig(
                                model="extra",
                                feature_mode=mode,
                                sample_weight=sample_weight,
                                params={
                                    "n_estimators": 350,
                                    "max_depth": depth,
                                    "min_samples_leaf": leaf,
                                    "random_state": random_state,
                                },
                            )
                        )
    return configs


def make_estimator(config: MetaConfig):
    if config.model == "logreg":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                C=float(config.params["C"]),
                solver="lbfgs",
                max_iter=5000,
                random_state=int(config.params["random_state"]),
            ),
        )
    if config.model == "hgb":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(
                learning_rate=float(config.params["learning_rate"]),
                max_leaf_nodes=int(config.params["max_leaf_nodes"]),
                max_iter=int(config.params["max_iter"]),
                l2_regularization=float(config.params["l2_regularization"]),
                random_state=int(config.params["random_state"]),
            ),
        )
    if config.model == "extra":
        class_weight = "balanced" if config.sample_weight == "balanced" else None
        return make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=int(config.params["n_estimators"]),
                max_depth=int(config.params["max_depth"]),
                min_samples_leaf=int(config.params["min_samples_leaf"]),
                class_weight=class_weight,
                n_jobs=-1,
                random_state=int(config.params["random_state"]),
            ),
        )
    raise ValueError(f"Unknown model: {config.model}")


def fit_estimator(config: MetaConfig, x_train: np.ndarray, y_train: np.ndarray):
    estimator = make_estimator(config)
    weights = None
    if config.sample_weight == "balanced" and config.model != "extra":
        weights = compute_sample_weight(class_weight="balanced", y=y_train)
    if weights is None:
        estimator.fit(x_train, y_train)
        return estimator
    if config.model == "logreg":
        estimator.fit(x_train, y_train, logisticregression__sample_weight=weights)
    elif config.model == "hgb":
        estimator.fit(x_train, y_train, histgradientboostingclassifier__sample_weight=weights)
    else:
        estimator.fit(x_train, y_train)
    return estimator


def crossfit_predict(panel_df: pd.DataFrame, feature_cols: list[str], config: MetaConfig) -> np.ndarray:
    out = np.zeros(len(panel_df), dtype=float)
    for fold in sorted(panel_df["fold"].unique()):
        train_mask = panel_df["fold"].ne(fold).to_numpy()
        valid_mask = ~train_mask
        y_train = panel_df.loc[train_mask, "y_true"].to_numpy(dtype=int)
        if len(np.unique(y_train)) < 2:
            out[valid_mask] = panel_df.loc[valid_mask, "reference_prob"].to_numpy(dtype=float)
            continue
        x_train = make_features(panel_df.loc[train_mask], feature_cols, config.feature_mode)
        x_valid = make_features(panel_df.loc[valid_mask], feature_cols, config.feature_mode)
        estimator = fit_estimator(config, x_train, y_train)
        out[valid_mask] = estimator.predict_proba(x_valid)[:, 1]
    return np.clip(out, 0.0, 1.0)


def rank_values(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average", pct=True).to_numpy(dtype=float)


def candidate_probabilities(reference_prob: np.ndarray, meta_prob: np.ndarray) -> list[tuple[str, str, np.ndarray]]:
    rows: list[tuple[str, str, np.ndarray]] = [("direct_meta", "direct", meta_prob)]
    for alpha in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00]:
        prob = ((1.0 - alpha) * reference_prob) + (alpha * meta_prob)
        rows.append((f"blend_{alpha:.2f}", "probability_blend", np.clip(prob, 0.0, 1.0)))
    ref_rank = rank_values(reference_prob)
    meta_rank = rank_values(meta_prob)
    for alpha in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]:
        prob = ((1.0 - alpha) * ref_rank) + (alpha * meta_rank)
        rows.append((f"rank_blend_{alpha:.2f}", "rank_blend", np.clip(prob, 0.0, 1.0)))
    for lo, hi in [(0.30, 0.70), (0.35, 0.65), (0.40, 0.60), (0.43, 0.57), (0.45, 0.55)]:
        band = (reference_prob >= lo) & (reference_prob <= hi)
        if not band.any():
            continue
        for weight in [0.25, 0.50, 0.75, 1.00]:
            prob = reference_prob.copy()
            prob[band] = ((1.0 - weight) * reference_prob[band]) + (weight * meta_prob[band])
            rows.append((f"overlay_{lo:.2f}_{hi:.2f}_{weight:.2f}", "uncertainty_overlay", np.clip(prob, 0.0, 1.0)))
    return rows


def summarize_prob(
    panel: str,
    candidate: str,
    method: str,
    config: MetaConfig,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    priors: list[float],
    primary_prior: float,
    reference_row: pd.Series,
) -> dict[str, Any]:
    threshold_rows = pd.DataFrame(
        [metric_row(panel, float(th), y_true, y_prob, priors) for th in threshold_grid(y_prob, extra_thresholds=[float(reference_row["threshold"])])]
    )
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    precision_col = prior_col("precision", primary_prior)
    best_f1 = threshold_rows.sort_values([f1_col, mcc_col, "f1", "specificity"], ascending=False).iloc[0]
    guarded = threshold_rows[
        (threshold_rows[f1_col] >= float(best_f1[f1_col]) - 0.0015)
        & (threshold_rows["f1"] >= float(threshold_rows["f1"].max()) - 0.004)
        & (threshold_rows["recall"] >= max(0.0, float(best_f1["recall"]) - 0.030))
    ].copy()
    if guarded.empty:
        guarded = threshold_rows[threshold_rows[f1_col] >= float(best_f1[f1_col]) - 0.0015].copy()
    if guarded.empty:
        guarded = threshold_rows.copy()
    selected = guarded.sort_values([mcc_col, f1_col, "specificity", precision_col, "recall"], ascending=False).iloc[0]
    row = selected.to_dict()
    row["candidate"] = candidate
    row["method"] = method
    row["config_label"] = config.label
    row["model"] = config.model
    row["feature_mode"] = config.feature_mode
    row["sample_weight"] = config.sample_weight
    row["params_json"] = json.dumps(config.params, sort_keys=True)
    for key in ["f1", "mcc", "specificity", "recall", "precision", f1_col, mcc_col, precision_col, "fp", "fn", "tn", "tp"]:
        row[f"{key}_reference"] = reference_row[key]
        row[f"{key}_delta"] = row[key] - reference_row[key]
    row["decision_score"] = (
        float(row[f"{f1_col}_delta"])
        + 0.25 * float(row[f"{mcc_col}_delta"])
        + 0.10 * float(row["specificity_delta"])
        - 0.0005 * max(0.0, float(row["fn_delta"]))
    )
    row["passes_guard"] = bool(
        (float(row[f"{f1_col}_delta"]) >= -0.0005)
        and (float(row["fn_delta"]) <= 8)
        and (
            float(row[f"{f1_col}_delta"]) >= 0.0005
            or float(row[f"{mcc_col}_delta"]) >= 0.002
            or (float(row["specificity_delta"]) > 0 and float(row["fp_delta"]) < 0 and float(row["fn_delta"]) <= 0)
        )
        and float(row["decision_score"]) > 0
    )
    return row


def reference_panel_rows(reference: pd.DataFrame, priors: list[float]) -> pd.DataFrame:
    out = reference.copy()
    out["blend_y_prob"] = out["reference_prob"].astype(float)
    out["prior_aware_threshold"] = out["reference_threshold"].astype(float)
    out["prior_aware_y_pred"] = out["reference_y_pred"].astype(int)
    summary = summarize_selected(out[KEY_COLS + ["blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred"]], priors)
    return summary[summary["scope"].isin(PANELS)].rename(columns={"scope": "dataset"})


def selected_predictions(
    reference: pd.DataFrame,
    panel_frames: dict[str, pd.DataFrame],
    decisions: pd.DataFrame,
    candidate_cache: dict[tuple[str, str], np.ndarray],
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for panel in PANELS:
        decision = decisions[decisions["panel"].eq(panel)].iloc[0]
        panel_df = panel_frames[panel].copy().reset_index(drop=True)
        out = panel_df[KEY_COLS].copy()
        if str(decision["recommendation"]) == "keep_reference":
            prob = panel_df["reference_prob"].to_numpy(dtype=float)
            threshold = panel_df["reference_threshold"].to_numpy(dtype=float)
            pred = panel_df["reference_y_pred"].to_numpy(dtype=int)
        else:
            key = (panel, str(decision["selected_candidate_id"]))
            prob = candidate_cache[key]
            threshold = np.full(len(panel_df), float(decision["threshold"]), dtype=float)
            pred = (prob >= threshold).astype(int)
        out["blend_y_prob"] = prob
        out["prior_aware_threshold"] = threshold
        out["prior_aware_y_pred"] = pred
        out["threshold_policy"] = "registry_stacking_guarded" if str(decision["recommendation"]) != "keep_reference" else "reference_current"
        out["registry_stacking_candidate"] = str(decision["selected_candidate"])
        out["registry_stacking_method"] = str(decision["selected_method"])
        parts.append(out)
    return pd.concat(parts, ignore_index=True).sort_values(KEY_COLS).reset_index(drop=True)


def comparison_to_reference(reference_summary: pd.DataFrame, selected_summary: pd.DataFrame) -> pd.DataFrame:
    compare_cols = [
        "f1",
        "mcc",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "tn",
        "fp",
        "fn",
        "tp",
        "f1_prior_80",
        "mcc_prior_80",
        "precision_prior_80",
        "predicted_positive_rate_prior_80",
    ]
    ref = reference_summary[["scope", *compare_cols]].copy()
    sel = selected_summary[["scope", *compare_cols]].copy()
    merged = ref.merge(sel, on="scope", suffixes=("_reference", "_selected"))
    for col in compare_cols:
        merged[f"{col}_delta"] = merged[f"{col}_selected"] - merged[f"{col}_reference"]
    return merged


def reference_option_rows(reference_panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for panel in PANELS:
        row = reference_panel.loc[panel].to_dict()
        item = {
            "dataset": panel,
            "candidate": REFERENCE_CANDIDATE,
            "method": "reference",
            "threshold": float(row["threshold"]),
            "decision_score": 0.0,
            "passes_guard": True,
        }
        for key, value in row.items():
            item[key] = value
        for key in [
            "f1",
            "mcc",
            "specificity",
            "recall",
            "precision",
            "fp",
            "fn",
            "tn",
            "tp",
            "f1_prior_80",
            "mcc_prior_80",
            "precision_prior_80",
        ]:
            item[f"{key}_delta"] = 0.0
        rows.append(item)
    return pd.DataFrame(rows)


def panel_options_for_global_selection(
    scores: pd.DataFrame,
    reference_options: pd.DataFrame,
    primary_prior: float,
    max_fn_delta_per_panel: int,
    topn_per_panel: int,
) -> dict[str, pd.DataFrame]:
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    options: dict[str, pd.DataFrame] = {}
    for panel in PANELS:
        ref = reference_options[reference_options["dataset"].eq(panel)].copy()
        panel_scores = scores[
            (scores["dataset"].eq(panel))
            & (scores["fn_delta"] <= max_fn_delta_per_panel)
            & (scores[f"{f1_col}_delta"] >= -0.0005)
            & (scores["decision_score"] > 0)
        ].copy()
        panel_scores = panel_scores.sort_values(
            ["decision_score", f"{f1_col}_delta", f"{mcc_col}_delta", "specificity_delta"],
            ascending=False,
        ).head(topn_per_panel)
        options[panel] = pd.concat([ref, panel_scores], ignore_index=True, sort=False)
    return options


def aggregate_panel_metrics(panel_rows: pd.DataFrame, priors: list[float]) -> dict[str, dict[str, float]]:
    expected_metric_keys = [
        "accuracy",
        "balanced_accuracy",
        "mcc",
        "f1",
        "precision",
        "recall",
        "specificity",
        "predicted_positive_rate",
        "all_positive_f1",
        "f1_margin_vs_all_positive",
        "fp_per_1000",
        "fn_per_1000",
    ]
    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "mcc",
        "f1",
        "precision",
        "recall",
        "specificity",
        *[prior_col(key, prior) for prior in priors for key in expected_metric_keys if prior_col(key, prior) in panel_rows.columns],
    ]
    macro = {col: float(panel_rows[col].mean()) for col in metric_cols if col in panel_rows.columns}
    for count_col in ["n", "actual_0", "actual_1", "tn", "fp", "fn", "tp"]:
        if count_col in panel_rows.columns:
            macro[count_col] = float(panel_rows[count_col].sum())

    counts = panel_rows[["tn", "fp", "fn", "tp"]].sum()
    pooled = metrics_from_counts(
        tn=float(counts["tn"]),
        fp=float(counts["fp"]),
        fn=float(counts["fn"]),
        tp=float(counts["tp"]),
    )
    pooled.update(
        {
            "tn": float(counts["tn"]),
            "fp": float(counts["fp"]),
            "fn": float(counts["fn"]),
            "tp": float(counts["tp"]),
            "n": float(panel_rows["n"].sum()) if "n" in panel_rows.columns else float(panel_rows[["tn", "fp", "fn", "tp"]].sum().sum()),
        }
    )
    for prior in priors:
        expected = expected_metrics(pooled["recall"], pooled["specificity"], prior)
        for key, value in expected.items():
            pooled[prior_col(key, prior)] = float(value)
    return {"macro": macro, "pooled": pooled}


def select_global_decisions(
    scores: pd.DataFrame,
    reference_panel: pd.DataFrame,
    priors: list[float],
    primary_prior: float,
    max_fn_delta_per_panel: int,
    global_max_fn_delta: int,
    topn_per_panel: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    reference_options = reference_option_rows(reference_panel)
    options = panel_options_for_global_selection(
        scores=scores,
        reference_options=reference_options,
        primary_prior=primary_prior,
        max_fn_delta_per_panel=max_fn_delta_per_panel,
        topn_per_panel=topn_per_panel,
    )
    reference_metrics = aggregate_panel_metrics(reference_options, priors)

    rows: list[dict[str, Any]] = []
    best_combo: pd.DataFrame | None = None
    best_score = -float("inf")
    option_lists = [options[panel].to_dict("records") for panel in PANELS]
    for combo in itertools.product(*option_lists):
        combo_df = pd.DataFrame(combo)
        total_fn_delta = float(combo_df["fn_delta"].sum())
        if total_fn_delta > global_max_fn_delta:
            continue
        metrics = aggregate_panel_metrics(combo_df, priors)
        pooled = metrics["pooled"]
        macro = metrics["macro"]
        pooled_ref = reference_metrics["pooled"]
        macro_ref = reference_metrics["macro"]
        pooled_f1_delta = float(pooled[f1_col] - pooled_ref[f1_col])
        macro_f1_delta = float(macro[f1_col] - macro_ref[f1_col])
        pooled_mcc_delta = float(pooled[mcc_col] - pooled_ref[mcc_col])
        macro_mcc_delta = float(macro[mcc_col] - macro_ref[mcc_col])
        pooled_spec_delta = float(pooled["specificity"] - pooled_ref["specificity"])
        macro_spec_delta = float(macro["specificity"] - macro_ref["specificity"])
        fp_delta = float(pooled["fp"] - pooled_ref["fp"])
        fn_delta = float(pooled["fn"] - pooled_ref["fn"])
        if pooled_f1_delta < -0.00025 or macro_f1_delta < -0.00025:
            continue
        if pooled_mcc_delta <= 0.0 and pooled_spec_delta <= 0.0:
            continue
        score = (
            pooled_f1_delta
            + 0.35 * pooled_mcc_delta
            + 0.20 * macro_mcc_delta
            + 0.10 * pooled_spec_delta
            - 0.00075 * max(0.0, fn_delta)
            + 0.00005 * max(0.0, -fp_delta)
        )
        candidate_row = {
            "global_score": score,
            "pooled_f1_prior_80_delta": pooled_f1_delta,
            "macro_f1_prior_80_delta": macro_f1_delta,
            "pooled_mcc_prior_80_delta": pooled_mcc_delta,
            "macro_mcc_prior_80_delta": macro_mcc_delta,
            "pooled_specificity_delta": pooled_spec_delta,
            "macro_specificity_delta": macro_spec_delta,
            "fp_delta": fp_delta,
            "fn_delta": fn_delta,
            "selected_panels": json.dumps({str(row["dataset"]): str(row["candidate"]) for row in combo}, sort_keys=True),
        }
        rows.append(candidate_row)
        if score > best_score:
            best_score = score
            best_combo = combo_df

    if best_combo is None:
        best_combo = reference_options.copy()
        rows.append(
            {
                "global_score": 0.0,
                "pooled_f1_prior_80_delta": 0.0,
                "macro_f1_prior_80_delta": 0.0,
                "pooled_mcc_prior_80_delta": 0.0,
                "macro_mcc_prior_80_delta": 0.0,
                "pooled_specificity_delta": 0.0,
                "macro_specificity_delta": 0.0,
                "fp_delta": 0.0,
                "fn_delta": 0.0,
                "selected_panels": json.dumps({panel: REFERENCE_CANDIDATE for panel in PANELS}, sort_keys=True),
            }
        )

    decisions: list[dict[str, Any]] = []
    for _, row in best_combo.iterrows():
        is_reference = str(row["candidate"]) == REFERENCE_CANDIDATE
        decisions.append(
            {
                "panel": row["dataset"],
                "recommendation": "keep_reference" if is_reference else "promote_registry_stacking_candidate",
                "selected_candidate_id": row["candidate"],
                "selected_candidate": row["candidate"],
                "selected_method": row["method"],
                "threshold": float(row["threshold"]),
                "f1_prior_80_delta": float(row.get("f1_prior_80_delta", 0.0)),
                "mcc_prior_80_delta": float(row.get("mcc_prior_80_delta", 0.0)),
                "f1_delta": float(row.get("f1_delta", 0.0)),
                "mcc_delta": float(row.get("mcc_delta", 0.0)),
                "specificity_delta": float(row.get("specificity_delta", 0.0)),
                "fp_delta": int(row.get("fp_delta", 0)),
                "fn_delta": int(row.get("fn_delta", 0)),
                "decision_score": float(row.get("decision_score", 0.0)),
            }
        )
    return pd.DataFrame(decisions), pd.DataFrame(rows).sort_values("global_score", ascending=False)


def write_notes(
    output_dir: Path,
    reference_run: Path,
    selected_summary: pd.DataFrame,
    comparison: pd.DataFrame,
    decisions: pd.DataFrame,
    source_count: int,
    config_count: int,
    args: argparse.Namespace,
) -> None:
    macro = selected_summary[selected_summary["scope"].eq("macro_equal_panel")].iloc[0]
    pooled = selected_summary[selected_summary["scope"].eq("pooled_all_rows")].iloc[0]
    macro_delta = comparison[comparison["scope"].eq("macro_equal_panel")].iloc[0]
    pooled_delta = comparison[comparison["scope"].eq("pooled_all_rows")].iloc[0]

    def fmt(value: Any, digits: int = 6) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.{digits}f}"
        return str(value)

    lines = [
        f"# Registry Stacking Exploration - {output_dir.name}",
        "",
        "## Scope",
        "",
        f"- Reference run: `{reference_run.relative_to(ROOT)}`",
        f"- Included source files: `{source_count}`",
        f"- Meta configs per panel: `{config_count}`",
        f"- Models: `{args.models}`",
        f"- Include analysis sources: `{bool(args.include_analysis)}`",
        f"- Include profile features: `{bool(args.include_profile_features)}`",
        f"- Primary simulated prior: `{args.primary_prior:.2f}`",
        "",
        "## Decision",
        "",
        "| Panel | Recommendation | Candidate | Method | F1@80 delta | MCC@80 delta | Specificity delta | FP delta | FN delta |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in decisions.sort_values("panel").iterrows():
        lines.append(
            f"| {row['panel']} | {row['recommendation']} | {row['selected_candidate']} | {row['selected_method']} | "
            f"{fmt(row['f1_prior_80_delta'])} | {fmt(row['mcc_prior_80_delta'])} | "
            f"{fmt(row['specificity_delta'])} | {fmt(row['fp_delta'], 0)} | {fmt(row['fn_delta'], 0)} |"
        )

    lines.extend(
        [
            "",
            "## Selected Summary",
            "",
            "| Scope | F1 | MCC | Specificity | Recall | F1@80 | MCC@80 | FP | FN |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            (
                f"| Macro | {fmt(macro['f1'])} | {fmt(macro['mcc'])} | {fmt(macro['specificity'])} | "
                f"{fmt(macro['recall'])} | {fmt(macro['f1_prior_80'])} | {fmt(macro['mcc_prior_80'])} | "
                f"{fmt(macro['fp'], 0)} | {fmt(macro['fn'], 0)} |"
            ),
            (
                f"| Pooled | {fmt(pooled['f1'])} | {fmt(pooled['mcc'])} | {fmt(pooled['specificity'])} | "
                f"{fmt(pooled['recall'])} | {fmt(pooled['f1_prior_80'])} | {fmt(pooled['mcc_prior_80'])} | "
                f"{fmt(pooled['fp'], 0)} | {fmt(pooled['fn'], 0)} |"
            ),
            "",
            "## Delta vs Reference",
            "",
            "| Scope | F1@80 delta | MCC@80 delta | F1 delta | MCC delta | Specificity delta | FP delta | FN delta |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            (
                f"| Macro | {fmt(macro_delta['f1_prior_80_delta'])} | {fmt(macro_delta['mcc_prior_80_delta'])} | "
                f"{fmt(macro_delta['f1_delta'])} | {fmt(macro_delta['mcc_delta'])} | "
                f"{fmt(macro_delta['specificity_delta'])} | {fmt(macro_delta['fp_delta'], 0)} | {fmt(macro_delta['fn_delta'], 0)} |"
            ),
            (
                f"| Pooled | {fmt(pooled_delta['f1_prior_80_delta'])} | {fmt(pooled_delta['mcc_prior_80_delta'])} | "
                f"{fmt(pooled_delta['f1_delta'])} | {fmt(pooled_delta['mcc_delta'])} | "
                f"{fmt(pooled_delta['specificity_delta'])} | {fmt(pooled_delta['fp_delta'], 0)} | {fmt(pooled_delta['fn_delta'], 0)} |"
            ),
            "",
            "## Interpretation",
            "",
            "This is an exploration run. Meta-stacking predictions are fold-safe: each validation fold is predicted by a meta-model trained on the other folds only. Candidate selection is still based on OOF results, so a promoted run must be treated as a model-registry milestone, not as final hidden-test proof.",
            "",
        ]
    )
    (output_dir / "experiment_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    warnings.filterwarnings("ignore", category=PerformanceWarning)
    args = parse_args()
    reference_run = Path(args.reference_run).resolve()
    priors = sorted(set(parse_float_list(args.priors) + [float(args.primary_prior)]))
    for prior in priors:
        if not 0.0 < prior < 1.0:
            raise ValueError(f"Invalid prior: {prior}")

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    output_dir = ROOT / "analysis" / f"{safe_slug(args.github_login)}_{timestamp}_registry_stacking_exploration"
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    reference = load_reference(reference_run)
    files = prediction_files(args.include_analysis, args.exclude_pattern)
    if args.max_sources and args.max_sources > 0:
        files = files[: args.max_sources]

    sources: list[SourceFrame] = []
    skipped: list[dict[str, Any]] = []
    for path in files:
        source = load_source_frame(path, args.include_profile_features)
        if source is None:
            skipped.append({"path": str(path.relative_to(ROOT)), "status": "skipped_no_usable_features"})
            continue
        sources.append(source)
    if not sources:
        raise ValueError("No usable registry prediction sources discovered.")

    configs = config_grid(parse_models(args.models), args.random_state)
    if args.max_configs_per_panel and args.max_configs_per_panel > 0:
        configs = configs[: args.max_configs_per_panel]
    reference_panel = reference_panel_rows(reference, priors).set_index("dataset")

    panel_frames: dict[str, pd.DataFrame] = {}
    panel_features: dict[str, list[str]] = {}
    manifest: list[dict[str, Any]] = []
    for panel in PANELS:
        frame, features, rows = build_panel_frame(panel, reference, sources)
        panel_frames[panel] = frame
        panel_features[panel] = features
        manifest.extend(rows)

    candidate_rows: list[dict[str, Any]] = []
    candidate_cache: dict[tuple[str, str], np.ndarray] = {}
    for panel in PANELS:
        frame = panel_frames[panel]
        feature_cols = panel_features[panel]
        y_true = frame["y_true"].to_numpy(dtype=int)
        reference_prob = frame["reference_prob"].to_numpy(dtype=float)
        reference_row = reference_panel.loc[panel]
        for config in configs:
            meta_prob = crossfit_predict(frame, feature_cols, config)
            for variant_name, method, prob in candidate_probabilities(reference_prob, meta_prob):
                candidate_id = f"{config.label}__{variant_name}"
                row = summarize_prob(
                    panel=panel,
                    candidate=candidate_id,
                    method=method,
                    config=config,
                    y_true=y_true,
                    y_prob=prob,
                    priors=priors,
                    primary_prior=args.primary_prior,
                    reference_row=reference_row,
                )
                row["feature_count"] = len(feature_cols)
                row["source_file_count"] = len(sources)
                candidate_rows.append(row)
                candidate_cache[(panel, candidate_id)] = prob
        print(f"{panel}: evaluated {len(configs)} configs with {len(feature_cols)} features")

    scores = pd.DataFrame(candidate_rows)
    f1_col = prior_col("f1", args.primary_prior)
    mcc_col = prior_col("mcc", args.primary_prior)
    global_scores = pd.DataFrame()
    if args.selection_mode == "global_constrained":
        decisions_df, global_scores = select_global_decisions(
            scores=scores,
            reference_panel=reference_panel,
            priors=priors,
            primary_prior=args.primary_prior,
            max_fn_delta_per_panel=args.max_fn_delta_per_panel,
            global_max_fn_delta=args.global_max_fn_delta,
            topn_per_panel=args.global_topn_per_panel,
        )
    else:
        decisions: list[dict[str, Any]] = []
        for panel in PANELS:
            panel_scores = scores[scores["dataset"].eq(panel)].copy()
            valid = panel_scores[
                panel_scores["passes_guard"] & (panel_scores["fn_delta"] <= args.max_fn_delta_per_panel)
            ].copy()
            if valid.empty:
                ref = reference_panel.loc[panel]
                decisions.append(
                    {
                        "panel": panel,
                        "recommendation": "keep_reference",
                        "selected_candidate_id": REFERENCE_CANDIDATE,
                        "selected_candidate": REFERENCE_CANDIDATE,
                        "selected_method": "reference",
                        "threshold": float(ref["threshold"]),
                        f"{f1_col}_delta": 0.0,
                        f"{mcc_col}_delta": 0.0,
                        "f1_prior_80_delta": 0.0,
                        "mcc_prior_80_delta": 0.0,
                        "f1_delta": 0.0,
                        "mcc_delta": 0.0,
                        "specificity_delta": 0.0,
                        "fp_delta": 0,
                        "fn_delta": 0,
                        "decision_score": 0.0,
                    }
                )
                continue
            selected = valid.sort_values(
                ["decision_score", f"{f1_col}_delta", f"{mcc_col}_delta", "specificity_delta"],
                ascending=False,
            ).iloc[0]
            decisions.append(
                {
                    "panel": panel,
                    "recommendation": "promote_registry_stacking_candidate",
                    "selected_candidate_id": selected["candidate"],
                    "selected_candidate": selected["candidate"],
                    "selected_method": selected["method"],
                    "threshold": float(selected["threshold"]),
                    f"{f1_col}_delta": float(selected[f"{f1_col}_delta"]),
                    f"{mcc_col}_delta": float(selected[f"{mcc_col}_delta"]),
                    "f1_prior_80_delta": float(selected.get("f1_prior_80_delta", selected[f"{f1_col}_delta"])),
                    "mcc_prior_80_delta": float(selected.get("mcc_prior_80_delta", selected[f"{mcc_col}_delta"])),
                    "f1_delta": float(selected["f1_delta"]),
                    "mcc_delta": float(selected["mcc_delta"]),
                    "specificity_delta": float(selected["specificity_delta"]),
                    "fp_delta": int(selected["fp_delta"]),
                    "fn_delta": int(selected["fn_delta"]),
                    "decision_score": float(selected["decision_score"]),
                }
            )
        decisions_df = pd.DataFrame(decisions)

    selected_preds = selected_predictions(reference, panel_frames, decisions_df, candidate_cache)
    selected_summary = summarize_selected(selected_preds, priors)
    ref_preds = reference[KEY_COLS + ["reference_prob", "reference_threshold", "reference_y_pred"]].copy()
    ref_preds = ref_preds.rename(
        columns={
            "reference_prob": "blend_y_prob",
            "reference_threshold": "prior_aware_threshold",
            "reference_y_pred": "prior_aware_y_pred",
        }
    )
    reference_summary = summarize_selected(ref_preds, priors)
    comparison = comparison_to_reference(reference_summary, selected_summary)

    output_dir.mkdir(parents=True)
    pd.DataFrame(manifest).to_csv(output_dir / "registry_feature_manifest.csv", index=False)
    if skipped:
        pd.DataFrame(skipped).to_csv(output_dir / "skipped_sources.csv", index=False)
    keep_score_cols = [
        "dataset",
        "candidate",
        "method",
        "model",
        "feature_mode",
        "sample_weight",
        "threshold",
        "decision_score",
        "passes_guard",
        f1_col,
        mcc_col,
        "f1",
        "mcc",
        "specificity",
        "recall",
        "precision",
        "fp",
        "fn",
        f"{f1_col}_delta",
        f"{mcc_col}_delta",
        "f1_delta",
        "mcc_delta",
        "specificity_delta",
        "fp_delta",
        "fn_delta",
        "feature_count",
        "params_json",
    ]
    scores[keep_score_cols].sort_values(["dataset", "decision_score"], ascending=[True, False]).to_csv(
        output_dir / "registry_stacking_candidate_scores.csv",
        index=False,
    )
    if not global_scores.empty:
        global_scores.head(5000).to_csv(output_dir / "global_candidate_scores.csv", index=False)
    decisions_df.to_csv(output_dir / "panel_decisions.csv", index=False)
    selected_preds.to_csv(output_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(output_dir / "selected_summary.csv", index=False)
    selected_summary.to_csv(output_dir / "results_summary.csv", index=False)
    reference_summary.to_csv(output_dir / "reference_summary.csv", index=False)
    comparison.to_csv(output_dir / "comparison_to_reference.csv", index=False)

    params = {
        "run_type": "registry_stacking_exploration",
        "reference_run": str(reference_run.relative_to(ROOT)),
        "source_file_count": len(sources),
        "config_count_per_panel": len(configs),
        "max_configs_per_panel": args.max_configs_per_panel,
        "models": parse_models(args.models),
        "include_analysis": bool(args.include_analysis),
        "include_profile_features": bool(args.include_profile_features),
        "primary_prior": args.primary_prior,
        "priors": priors,
        "random_state": args.random_state,
        "max_fn_delta_per_panel": args.max_fn_delta_per_panel,
        "selection_mode": args.selection_mode,
        "global_max_fn_delta": args.global_max_fn_delta,
        "global_topn_per_panel": args.global_topn_per_panel,
    }
    (output_dir / "model_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    write_notes(output_dir, reference_run, selected_summary, comparison, decisions_df, len(sources), len(configs), args)

    print(f"Wrote registry stacking exploration: {output_dir}")
    print(decisions_df.to_string(index=False))
    print(selected_summary[selected_summary["scope"].isin(["macro_equal_panel", "pooled_all_rows"])].to_string(index=False))


if __name__ == "__main__":
    main()
