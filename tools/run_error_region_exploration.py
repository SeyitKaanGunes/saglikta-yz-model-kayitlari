from __future__ import annotations

import argparse
import json
import math
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from optimize_prior_shift_thresholds import (
    ROOT,
    metric_row,
    prior_col,
    summarize_selected,
    threshold_grid,
)


DEFAULT_REFERENCE_RUN = ROOT / "ensemble" / "alperen_04.06.2026-19.57_master_constrained"
KEY_COLS = ["dataset", "fold", "Variant_ID", "y_true"]
DEFAULT_PANELS = ["master", "pah"]
DEFAULT_PRIORS = [0.70, 0.80, 0.90]
PRIMARY_PRIOR = 0.80
BASELINE_CANDIDATE = "reference_current"
RESERVED_RAW_COLS = {"Variant_ID", "Label"}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_type: str
    feature_mode: str
    target_mode: str
    top_k: int


DEFAULT_MODEL_SPECS = [
    ModelSpec("logistic_profile_label", "logistic", "profile", "label", 0),
    ModelSpec("hgb_profile_label", "hgb", "profile", "label", 0),
    ModelSpec("extra_profile_label", "extra_trees", "profile", "label", 0),
    ModelSpec("rf_profile_label", "random_forest", "profile", "label", 0),
    ModelSpec("logistic_label_top80", "logistic", "label_topk", "label", 80),
    ModelSpec("hgb_label_top80", "hgb", "label_topk", "label", 80),
    ModelSpec("extra_label_top80", "extra_trees", "label_topk", "label", 80),
    ModelSpec("extra_error_top80", "extra_trees", "error_topk", "label", 80),
    ModelSpec("hgb_error_top80", "hgb", "error_topk", "label", 80),
    ModelSpec("extra_fp_risk_top80", "extra_trees", "fp_topk", "fp_risk", 80),
    ModelSpec("extra_fn_risk_top80", "extra_trees", "fn_topk", "fn_risk", 80),
    ModelSpec("hgb_fp_risk_top80", "hgb", "fp_topk", "fp_risk", 80),
    ModelSpec("hgb_fn_risk_top80", "hgb", "fn_topk", "fn_risk", 80),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Explore fold-safe error-region meta corrections for MASTER/PAH without changing "
            "the base training pipeline."
        )
    )
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--reference-run", default=str(DEFAULT_REFERENCE_RUN))
    parser.add_argument("--panels", default=",".join(DEFAULT_PANELS), help="Comma-separated panels or all.")
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument("--primary-prior", type=float, default=PRIMARY_PRIOR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=80)
    parser.add_argument("--max-threshold-rows-per-candidate", type=int, default=0)
    parser.add_argument("--blend-weights", default="0.15,0.30,0.50,0.70,1.00")
    parser.add_argument("--risk-weights", default="0.20,0.40,0.60,0.80")
    parser.add_argument("--overlay-weights", default="0.35,0.60,0.85,1.00")
    parser.add_argument("--overlay-bands", default="0.30:0.70,0.35:0.65,0.40:0.60")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_bands(value: str) -> list[tuple[float, float]]:
    bands: list[tuple[float, float]] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        lower, upper = item.split(":", maxsplit=1)
        lo = float(lower)
        hi = float(upper)
        if not 0.0 <= lo < hi <= 1.0:
            raise ValueError(f"Invalid band: {item}")
        bands.append((lo, hi))
    return bands


def parse_panels(value: str, valid: list[str]) -> list[str]:
    if value.strip().lower() == "all":
        return valid
    panels = [item.strip().lower() for item in value.split(",") if item.strip()]
    unknown = sorted(set(panels) - set(valid))
    if unknown:
        raise ValueError(f"Unknown panels: {unknown}. Valid: {valid}")
    return panels


def train_zip_path() -> Path:
    candidates = sorted(
        [path for path in ROOT.glob("*.zip") if "TRAIN" in path.name.upper()],
        key=lambda path: path.name,
    )
    if not candidates:
        raise FileNotFoundError("Could not find the train-set zip in the model registry root.")
    return candidates[0]


def load_frames() -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(train_zip_path()) as zf:
        for name in zf.namelist():
            if name.endswith(".csv") and not name.startswith("__MACOSX/"):
                short = Path(name).name.replace("YARISMA_TRAIN_", "").replace(".csv", "").lower()
                with zf.open(name) as handle:
                    frames[short] = pd.read_csv(handle)
    return frames


def prediction_threshold_column(df: pd.DataFrame) -> str:
    for col in ["prior_aware_threshold", "selected_threshold", "best_mcc_threshold", "best_f1_threshold"]:
        if col in df.columns:
            return col
    raise ValueError("Reference predictions have no usable threshold column.")


def load_reference_predictions(reference_run: Path) -> pd.DataFrame:
    path = reference_run / "selected_blend_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing reference predictions: {path}")
    df = pd.read_csv(path)
    required = {*KEY_COLS, "blend_y_prob"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    threshold_col = prediction_threshold_column(df)
    out = df.copy()
    out["prior_aware_threshold"] = out[threshold_col].astype(float)
    out["prior_aware_y_pred"] = (out["blend_y_prob"].astype(float) >= out["prior_aware_threshold"]).astype(int)
    return out.sort_values(KEY_COLS).reset_index(drop=True)


def prefix_of(col: str) -> str:
    return col.split("_", 1)[0] if "_" in col else col


def add_static_profile_features(raw: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [col for col in raw.columns if col not in RESERVED_RAW_COLS]
    numeric_cols = [col for col in feature_cols if pd.api.types.is_numeric_dtype(raw[col])]
    categorical_cols = [col for col in feature_cols if col not in numeric_cols]

    out = pred[KEY_COLS + ["blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred"]].copy()
    prob = out["blend_y_prob"].clip(1e-6, 1.0 - 1e-6)
    out["base_prob"] = prob
    out["base_logit"] = np.log(prob / (1.0 - prob))
    out["base_margin"] = out["blend_y_prob"] - out["prior_aware_threshold"]
    out["base_abs_margin"] = out["base_margin"].abs()
    out["base_entropy"] = -(prob * np.log(prob) + (1.0 - prob) * np.log(1.0 - prob))
    out["base_pred"] = out["prior_aware_y_pred"].astype(float)

    missing = raw[feature_cols].isna()
    out["missing_total_count"] = missing.sum(axis=1).astype(float).to_numpy()
    out["missing_total_rate"] = missing.mean(axis=1).astype(float).to_numpy()

    if numeric_cols:
        numeric = raw[numeric_cols].apply(pd.to_numeric, errors="coerce")
        out["numeric_missing_count"] = numeric.isna().sum(axis=1).astype(float).to_numpy()
        out["numeric_missing_rate"] = numeric.isna().mean(axis=1).astype(float).to_numpy()
        out["numeric_row_mean"] = numeric.mean(axis=1, skipna=True).fillna(0.0).to_numpy()
        out["numeric_row_std"] = numeric.std(axis=1, skipna=True).fillna(0.0).to_numpy()
        out["numeric_row_min"] = numeric.min(axis=1, skipna=True).fillna(0.0).to_numpy()
        out["numeric_row_max"] = numeric.max(axis=1, skipna=True).fillna(0.0).to_numpy()
    else:
        for col in [
            "numeric_missing_count",
            "numeric_missing_rate",
            "numeric_row_mean",
            "numeric_row_std",
            "numeric_row_min",
            "numeric_row_max",
        ]:
            out[col] = 0.0

    if categorical_cols:
        out["categorical_missing_count"] = raw[categorical_cols].isna().sum(axis=1).astype(float).to_numpy()
        out["categorical_missing_rate"] = raw[categorical_cols].isna().mean(axis=1).astype(float).to_numpy()
    else:
        out["categorical_missing_count"] = 0.0
        out["categorical_missing_rate"] = 0.0

    prefix_map: dict[str, list[str]] = {}
    for col in feature_cols:
        prefix_map.setdefault(prefix_of(col).lower(), []).append(col)
    for prefix, cols in sorted(prefix_map.items()):
        prefix_missing = raw[cols].isna()
        out[f"missing_{prefix}_count"] = prefix_missing.sum(axis=1).astype(float).to_numpy()
        out[f"missing_{prefix}_rate"] = prefix_missing.mean(axis=1).astype(float).to_numpy()

    raw_numeric = raw[numeric_cols].copy()
    raw_numeric.columns = [f"raw__{col}" for col in raw_numeric.columns]
    cat = raw[categorical_cols].copy()
    cat.columns = [f"cat__{col}" for col in cat.columns]
    merged = pd.concat([out.reset_index(drop=True), raw_numeric.reset_index(drop=True), cat.reset_index(drop=True)], axis=1)
    return merged


def panel_frame(frames: dict[str, pd.DataFrame], predictions: pd.DataFrame, panel: str) -> pd.DataFrame:
    raw = frames[panel].copy()
    pred = predictions[predictions["dataset"].eq(panel)].copy().sort_values(["fold", "Variant_ID"]).reset_index(drop=True)
    merged = pred.merge(raw, on="Variant_ID", how="left", validate="one_to_one")
    if merged["Label"].isna().any():
        raise ValueError(f"Raw rows could not be matched for panel {panel}.")
    if not (merged["Label"].astype(int).to_numpy() == merged["y_true"].astype(int).to_numpy()).all():
        raise ValueError(f"Label mismatch after raw merge for panel {panel}.")
    raw_aligned = merged[raw.columns].copy()
    pred_aligned = merged[pred.columns].copy()
    enriched = add_static_profile_features(raw_aligned, pred_aligned)
    enriched["base_error"] = (enriched["prior_aware_y_pred"].astype(int) != enriched["y_true"].astype(int)).astype(int)
    enriched["base_fp"] = (
        (enriched["prior_aware_y_pred"].astype(int) == 1) & (enriched["y_true"].astype(int) == 0)
    ).astype(int)
    enriched["base_fn"] = (
        (enriched["prior_aware_y_pred"].astype(int) == 0) & (enriched["y_true"].astype(int) == 1)
    ).astype(int)
    return enriched.sort_values(KEY_COLS).reset_index(drop=True)


def base_profile_columns(df: pd.DataFrame) -> list[str]:
    excluded = {*KEY_COLS, "blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred", "base_error", "base_fp", "base_fn"}
    cols = [
        col
        for col in df.columns
        if col not in excluded
        and not col.startswith("raw__")
        and not col.startswith("cat__")
        and pd.api.types.is_numeric_dtype(df[col])
    ]
    return cols


def raw_numeric_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.startswith("raw__") and pd.api.types.is_numeric_dtype(df[col])]


def cat_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.startswith("cat__")]


def target_for_mode(train: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "label":
        return train["y_true"].to_numpy(dtype=int)
    if mode == "error":
        return train["base_error"].to_numpy(dtype=int)
    if mode == "fp":
        return train["base_fp"].to_numpy(dtype=int)
    if mode == "fn":
        return train["base_fn"].to_numpy(dtype=int)
    raise ValueError(f"Unknown feature target mode: {mode}")


def select_numeric_columns(train: pd.DataFrame, columns: list[str], target: np.ndarray, limit: int) -> list[str]:
    if limit <= 0:
        return []
    target_series = pd.Series(target, index=train.index).astype(float)
    scores: list[tuple[float, str]] = []
    for col in columns:
        series = pd.to_numeric(train[col], errors="coerce")
        if series.notna().sum() < 8 or series.nunique(dropna=True) <= 1:
            continue
        filled = series.fillna(float(series.median()))
        corr = filled.corr(target_series)
        if pd.isna(corr):
            continue
        missing_delta = abs(float(series.isna().astype(float).corr(target_series) or 0.0))
        score = abs(float(corr)) + 0.25 * missing_delta
        scores.append((score, col))
    scores.sort(reverse=True)
    return [col for _, col in scores[:limit]]


def frequency_encode_categories(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_features: dict[str, pd.Series] = {}
    valid_features: dict[str, pd.Series] = {}
    for col in columns:
        train_values = train[col].astype("object").where(train[col].notna(), "__NA__").astype(str)
        valid_values = valid[col].astype("object").where(valid[col].notna(), "__NA__").astype(str)
        freq = train_values.value_counts(normalize=True, dropna=False)
        train_features[f"{col}__freq"] = train_values.map(freq).fillna(0.0).astype(float)
        valid_features[f"{col}__freq"] = valid_values.map(freq).fillna(0.0).astype(float)
        train_features[f"{col}__missing"] = train[col].isna().astype(float)
        valid_features[f"{col}__missing"] = valid[col].isna().astype(float)
    return pd.DataFrame(train_features, index=train.index), pd.DataFrame(valid_features, index=valid.index)


def matrices_for_fold(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    spec: ModelSpec,
    top_k_override: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    train = df.iloc[train_idx].copy()
    valid = df.iloc[valid_idx].copy()
    profile_cols = base_profile_columns(df)
    raw_cols = raw_numeric_columns(df)
    cats = cat_columns(df)

    selected_raw: list[str] = []
    if spec.feature_mode == "label_topk":
        selected_raw = select_numeric_columns(train, raw_cols, target_for_mode(train, "label"), top_k_override or spec.top_k)
    elif spec.feature_mode == "error_topk":
        selected_raw = select_numeric_columns(train, raw_cols, target_for_mode(train, "error"), top_k_override or spec.top_k)
    elif spec.feature_mode == "fp_topk":
        selected_raw = select_numeric_columns(train, raw_cols, target_for_mode(train, "fp"), top_k_override or spec.top_k)
    elif spec.feature_mode == "fn_topk":
        selected_raw = select_numeric_columns(train, raw_cols, target_for_mode(train, "fn"), top_k_override or spec.top_k)
    elif spec.feature_mode != "profile":
        raise ValueError(f"Unknown feature mode: {spec.feature_mode}")

    base_train = train[profile_cols + selected_raw].copy()
    base_valid = valid[profile_cols + selected_raw].copy()
    cat_train, cat_valid = frequency_encode_categories(train, valid, cats)
    X_train = pd.concat([base_train, cat_train], axis=1)
    X_valid = pd.concat([base_valid, cat_valid], axis=1)

    if spec.target_mode == "label":
        y_train = train["y_true"].to_numpy(dtype=int)
    elif spec.target_mode == "fp_risk":
        y_train = train["base_fp"].to_numpy(dtype=int)
    elif spec.target_mode == "fn_risk":
        y_train = train["base_fn"].to_numpy(dtype=int)
    else:
        raise ValueError(f"Unknown target mode: {spec.target_mode}")
    return X_train, X_valid, y_train


def balanced_sample_weight(y: np.ndarray) -> np.ndarray:
    counts = pd.Series(y).value_counts().to_dict()
    n = len(y)
    weights = np.ones(n, dtype=float)
    for klass, count in counts.items():
        if count:
            weights[y == int(klass)] = n / (len(counts) * count)
    return weights


def fit_predict_model(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    seed: int,
) -> np.ndarray:
    if len(np.unique(y_train)) < 2:
        return np.zeros(len(X_valid), dtype=float)

    if spec.model_type == "logistic":
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1500, class_weight="balanced", C=0.75, random_state=seed),
        )
        model.fit(X_train, y_train)
        return model.predict_proba(X_valid)[:, 1]

    if spec.model_type == "extra_trees":
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=450,
                max_depth=9,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
        )
        model.fit(X_train, y_train)
        return model.predict_proba(X_valid)[:, 1]

    if spec.model_type == "random_forest":
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=350,
                max_depth=8,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            ),
        )
        model.fit(X_train, y_train)
        return model.predict_proba(X_valid)[:, 1]

    if spec.model_type == "hgb":
        imputer = SimpleImputer(strategy="median")
        X_train_i = imputer.fit_transform(X_train)
        X_valid_i = imputer.transform(X_valid)
        model = HistGradientBoostingClassifier(
            max_iter=220,
            learning_rate=0.045,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            l2_regularization=0.20,
            random_state=seed,
        )
        model.fit(X_train_i, y_train, sample_weight=balanced_sample_weight(y_train))
        return model.predict_proba(X_valid_i)[:, 1]

    raise ValueError(f"Unknown model type: {spec.model_type}")


def oof_model_predictions(panel: str, df: pd.DataFrame, specs: list[ModelSpec], seed: int, top_k: int) -> pd.DataFrame:
    out = df[KEY_COLS + ["blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred", "base_error", "base_fp", "base_fn"]].copy()
    for spec in specs:
        out[spec.name] = np.nan

    for fold in sorted(df["fold"].unique()):
        train_idx = df.index[~df["fold"].eq(fold)].to_numpy()
        valid_idx = df.index[df["fold"].eq(fold)].to_numpy()
        for idx, spec in enumerate(specs):
            X_train, X_valid, y_train = matrices_for_fold(df, train_idx, valid_idx, spec, top_k_override=top_k)
            out.loc[valid_idx, spec.name] = fit_predict_model(
                spec,
                X_train,
                y_train,
                X_valid,
                seed=seed + int(fold) * 100 + idx,
            )
        print(f"  {panel}: fold {fold} meta predictions done")

    return out


def rank_normalize(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average", pct=True).to_numpy(dtype=float)


def apply_uncertain_overlay(base: np.ndarray, source: np.ndarray, lower: float, upper: float, weight: float) -> np.ndarray:
    out = base.astype(float).copy()
    mask = (base >= lower) & (base <= upper)
    out[mask] = ((1.0 - weight) * base[mask]) + (weight * source[mask])
    return np.clip(out, 0.0, 1.0)


def build_candidate_probabilities(
    oof: pd.DataFrame,
    specs: list[ModelSpec],
    blend_weights: list[float],
    risk_weights: list[float],
    overlay_weights: list[float],
    overlay_bands: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    base = oof["blend_y_prob"].to_numpy(dtype=float)
    candidates: list[dict[str, Any]] = [
        {
            "candidate": BASELINE_CANDIDATE,
            "method": "reference",
            "source": BASELINE_CANDIDATE,
            "prob": base,
        }
    ]

    direct_sources = [spec.name for spec in specs if spec.target_mode == "label"]
    fp_sources = [spec.name for spec in specs if spec.target_mode == "fp_risk"]
    fn_sources = [spec.name for spec in specs if spec.target_mode == "fn_risk"]

    for source in direct_sources:
        prob = oof[source].to_numpy(dtype=float)
        candidates.append({"candidate": f"single__{source}", "method": "single_meta", "source": source, "prob": prob})
        for weight in blend_weights:
            blended = ((1.0 - weight) * base) + (weight * prob)
            candidates.append(
                {
                    "candidate": f"blend_{weight:.2f}__{source}",
                    "method": "probability_blend",
                    "source": source,
                    "weight": weight,
                    "prob": np.clip(blended, 0.0, 1.0),
                }
            )
            rank_blended = ((1.0 - weight) * rank_normalize(base)) + (weight * rank_normalize(prob))
            candidates.append(
                {
                    "candidate": f"rank_blend_{weight:.2f}__{source}",
                    "method": "rank_blend",
                    "source": source,
                    "weight": weight,
                    "prob": np.clip(rank_blended, 0.0, 1.0),
                }
            )
        for lower, upper in overlay_bands:
            for weight in overlay_weights:
                candidates.append(
                    {
                        "candidate": f"overlay_{lower:.2f}_{upper:.2f}_{weight:.2f}__{source}",
                        "method": "uncertainty_overlay",
                        "source": source,
                        "weight": weight,
                        "lower": lower,
                        "upper": upper,
                        "prob": apply_uncertain_overlay(base, prob, lower, upper, weight),
                    }
                )

    base_pred = oof["prior_aware_y_pred"].to_numpy(dtype=int)
    for fp_source in fp_sources:
        fp_risk = oof[fp_source].to_numpy(dtype=float)
        for weight in risk_weights:
            adjusted = base.copy()
            mask = base_pred == 1
            adjusted[mask] = adjusted[mask] * (1.0 - weight * fp_risk[mask])
            candidates.append(
                {
                    "candidate": f"fp_risk_down_{weight:.2f}__{fp_source}",
                    "method": "fp_risk_downshift",
                    "source": fp_source,
                    "weight": weight,
                    "prob": np.clip(adjusted, 0.0, 1.0),
                }
            )

    for fn_source in fn_sources:
        fn_risk = oof[fn_source].to_numpy(dtype=float)
        for weight in risk_weights:
            adjusted = base.copy()
            mask = base_pred == 0
            adjusted[mask] = adjusted[mask] + weight * fn_risk[mask] * (1.0 - adjusted[mask])
            candidates.append(
                {
                    "candidate": f"fn_risk_up_{weight:.2f}__{fn_source}",
                    "method": "fn_risk_upshift",
                    "source": fn_source,
                    "weight": weight,
                    "prob": np.clip(adjusted, 0.0, 1.0),
                }
            )

    for fp_source in fp_sources:
        for fn_source in fn_sources:
            fp_risk = oof[fp_source].to_numpy(dtype=float)
            fn_risk = oof[fn_source].to_numpy(dtype=float)
            for weight in risk_weights:
                adjusted = base.copy()
                pos_mask = base_pred == 1
                neg_mask = base_pred == 0
                adjusted[pos_mask] = adjusted[pos_mask] * (1.0 - weight * fp_risk[pos_mask])
                adjusted[neg_mask] = adjusted[neg_mask] + weight * fn_risk[neg_mask] * (1.0 - adjusted[neg_mask])
                candidates.append(
                    {
                        "candidate": f"dual_risk_{weight:.2f}__{fp_source}__{fn_source}",
                        "method": "dual_risk_shift",
                        "source": f"{fp_source}+{fn_source}",
                        "weight": weight,
                        "prob": np.clip(adjusted, 0.0, 1.0),
                    }
                )

    return candidates


def evaluate_probability_vector(
    panel: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    priors: list[float],
    extra_thresholds: list[float] | None = None,
) -> pd.DataFrame:
    rows = [
        metric_row(panel, float(threshold), y_true, y_prob, priors)
        for threshold in threshold_grid(y_prob, extra_thresholds=extra_thresholds)
    ]
    return pd.DataFrame(rows)


def selected_row_for_candidate(
    frontier: pd.DataFrame,
    baseline: pd.Series,
    panel: str,
    primary_prior: float,
) -> pd.Series:
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    best_expected = frontier.sort_values([f1_col, mcc_col, "f1", "specificity"], ascending=False).iloc[0]

    if panel == "pah":
        max_f1_drop = 0.001
        max_fn_increase = 2
        recall_drop = 0.015
    else:
        max_f1_drop = 0.002
        max_fn_increase = 25
        recall_drop = 0.035

    guarded = frontier[
        (frontier[f1_col] >= float(best_expected[f1_col]) - max_f1_drop)
        & (frontier["f1"] >= float(baseline["f1"]) - 0.004)
        & (frontier["fn"] <= int(baseline["fn"]) + max_fn_increase)
        & (frontier["recall"] >= max(0.0, float(baseline["recall"]) - recall_drop))
    ].copy()
    if guarded.empty:
        guarded = frontier[
            (frontier[f1_col] >= float(best_expected[f1_col]) - max_f1_drop)
            & (frontier["fn"] <= int(baseline["fn"]) + max_fn_increase)
        ].copy()
    if guarded.empty:
        guarded = frontier.copy()
    return guarded.sort_values([mcc_col, f1_col, "specificity", "f1", "fn"], ascending=[False, False, False, False, True]).iloc[0]


def evaluate_panel_candidates(
    panel: str,
    oof: pd.DataFrame,
    candidates: list[dict[str, Any]],
    priors: list[float],
    primary_prior: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    y_true = oof["y_true"].to_numpy(dtype=int)
    reference_threshold = float(oof["prior_aware_threshold"].mode().iloc[0])
    selected_rows: list[dict[str, Any]] = []
    frontier_rows: list[pd.DataFrame] = []
    prob_by_candidate: dict[str, np.ndarray] = {}
    baseline_selected: pd.Series | None = None

    for spec in candidates:
        name = str(spec["candidate"])
        prob = np.asarray(spec["prob"], dtype=float)
        prob_by_candidate[name] = prob
        frontier = evaluate_probability_vector(panel, y_true, prob, priors, extra_thresholds=[reference_threshold])
        frontier.insert(0, "candidate", name)
        frontier.insert(1, "method", str(spec.get("method", "")))
        frontier.insert(2, "source", str(spec.get("source", "")))
        frontier.insert(3, "weight", spec.get("weight", np.nan))
        frontier.insert(4, "lower", spec.get("lower", np.nan))
        frontier.insert(5, "upper", spec.get("upper", np.nan))

        if name == BASELINE_CANDIDATE:
            current = frontier[np.isclose(frontier["threshold"], reference_threshold)]
            baseline_selected = current.iloc[0] if not current.empty else frontier.sort_values("threshold").iloc[0]
            chosen = baseline_selected.copy()
            strategy = "reference_threshold"
        else:
            if baseline_selected is None:
                raise ValueError("Reference candidate must be evaluated first.")
            chosen = selected_row_for_candidate(frontier, baseline_selected, panel, primary_prior)
            strategy = "explore_guarded"

        row = chosen.to_dict()
        row["strategy"] = strategy
        selected_rows.append(row)
        frontier_rows.append(frontier)

    return pd.DataFrame(selected_rows), pd.concat(frontier_rows, ignore_index=True), prob_by_candidate


def choose_panel_candidate(scores: pd.DataFrame, panel: str, primary_prior: float) -> dict[str, Any]:
    f1_col = prior_col("f1", primary_prior)
    mcc_col = prior_col("mcc", primary_prior)
    baseline = scores[scores["candidate"].eq(BASELINE_CANDIDATE)].iloc[0]
    non_base = scores[~scores["candidate"].eq(BASELINE_CANDIDATE)].copy()

    if panel == "pah":
        strict = non_base[
            (non_base[f1_col] >= float(baseline[f1_col]) + 0.001)
            & (non_base[mcc_col] >= float(baseline[mcc_col]))
            & (non_base["fn"] <= int(baseline["fn"]) + 1)
        ].copy()
        balanced = non_base[
            (non_base[f1_col] >= float(baseline[f1_col]))
            & (non_base[mcc_col] > float(baseline[mcc_col]))
            & (non_base["specificity"] > float(baseline["specificity"]))
            & (non_base["fn"] <= int(baseline["fn"]) + 2)
        ].copy()
    else:
        strict = non_base[
            (non_base[f1_col] >= float(baseline[f1_col]) + 0.002)
            & (non_base[mcc_col] >= float(baseline[mcc_col]) - 0.002)
            & (non_base["fn"] <= int(baseline["fn"]) + 20)
        ].copy()
        balanced = non_base[
            (non_base[f1_col] >= float(baseline[f1_col]) - 0.0015)
            & (non_base[mcc_col] > float(baseline[mcc_col]) + 0.003)
            & (non_base["specificity"] > float(baseline["specificity"]) + 0.010)
            & (non_base["fn"] <= int(baseline["fn"]) + 25)
        ].copy()

    def score_frame(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out["selection_score"] = (
            out[f1_col]
            + 0.20 * out[mcc_col]
            + 0.04 * out["specificity"]
            - 0.0004 * (out["fn"] - int(baseline["fn"])).clip(lower=0)
        )
        return out.sort_values(["selection_score", f1_col, mcc_col, "specificity"], ascending=False)

    if not strict.empty:
        selected = score_frame(strict).iloc[0]
        recommendation = "promote_score_jump_candidate"
    elif not balanced.empty:
        selected = score_frame(balanced).iloc[0]
        recommendation = "promote_balanced_candidate"
    else:
        selected = baseline
        recommendation = "keep_reference"

    specificity_alt = non_base[
        (non_base["specificity"] > float(baseline["specificity"]))
        & (non_base["fp"] < int(baseline["fp"]))
        & (non_base[f1_col] >= float(baseline[f1_col]) - 0.006)
    ].copy()
    if not specificity_alt.empty:
        alt = specificity_alt.sort_values(["specificity", mcc_col, f1_col], ascending=False).iloc[0]
    else:
        alt = selected

    return {
        "panel": panel,
        "recommendation": recommendation,
        "selected_candidate": str(selected["candidate"]),
        "selected_method": str(selected.get("method", "")),
        "selected_source": str(selected.get("source", "")),
        "specificity_alternative": str(alt["candidate"]),
        "baseline_f1_prior_80": float(baseline[f1_col]),
        "baseline_mcc_prior_80": float(baseline[mcc_col]),
        "baseline_f1": float(baseline["f1"]),
        "baseline_mcc": float(baseline["mcc"]),
        "baseline_specificity": float(baseline["specificity"]),
        "baseline_recall": float(baseline["recall"]),
        "baseline_fp": int(baseline["fp"]),
        "baseline_fn": int(baseline["fn"]),
        "selected_f1_prior_80": float(selected[f1_col]),
        "selected_mcc_prior_80": float(selected[mcc_col]),
        "selected_f1": float(selected["f1"]),
        "selected_mcc": float(selected["mcc"]),
        "selected_specificity": float(selected["specificity"]),
        "selected_recall": float(selected["recall"]),
        "selected_fp": int(selected["fp"]),
        "selected_fn": int(selected["fn"]),
        "f1_prior_80_delta": float(selected[f1_col] - baseline[f1_col]),
        "mcc_prior_80_delta": float(selected[mcc_col] - baseline[mcc_col]),
        "f1_delta": float(selected["f1"] - baseline["f1"]),
        "mcc_delta": float(selected["mcc"] - baseline["mcc"]),
        "specificity_delta": float(selected["specificity"] - baseline["specificity"]),
        "recall_delta": float(selected["recall"] - baseline["recall"]),
        "fp_delta": int(selected["fp"] - baseline["fp"]),
        "fn_delta": int(selected["fn"] - baseline["fn"]),
    }


def build_selected_predictions(
    reference: pd.DataFrame,
    panel_scores: pd.DataFrame,
    decisions: list[dict[str, Any]],
    prob_maps: dict[str, dict[str, np.ndarray]],
) -> pd.DataFrame:
    out = reference.copy()
    for decision in decisions:
        if decision["recommendation"] == "keep_reference":
            continue
        panel = str(decision["panel"])
        candidate = str(decision["selected_candidate"])
        selected = panel_scores[
            panel_scores["panel"].eq(panel) & panel_scores["candidate"].eq(candidate)
        ].iloc[0]
        prob = prob_maps[panel][candidate]
        mask = out["dataset"].eq(panel)
        ordered_keys = out.loc[mask, KEY_COLS].sort_values(KEY_COLS).reset_index(drop=True)
        target = out.loc[mask].sort_values(KEY_COLS).copy()
        if len(target) != len(prob):
            raise ValueError(f"Probability length mismatch for {panel}.")
        if not ordered_keys.equals(target[KEY_COLS].reset_index(drop=True)):
            raise ValueError(f"Panel ordering check failed for {panel}.")
        sorted_index = target.index.to_numpy()
        out.loc[sorted_index, "blend_y_prob"] = prob
        out.loc[sorted_index, "prior_aware_threshold"] = float(selected["threshold"])
        out.loc[sorted_index, "prior_aware_y_pred"] = (prob >= float(selected["threshold"])).astype(int)
        out.loc[sorted_index, "exploration_candidate"] = candidate
    out["exploration_candidate"] = out["exploration_candidate"].fillna(BASELINE_CANDIDATE)
    return out


def comparison_to_reference(reference_summary: pd.DataFrame, selected_summary: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "f1",
        "mcc",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_prior_80",
        "mcc_prior_80",
        "precision_prior_80",
        "fp",
        "fn",
        "tn",
        "tp",
    ]
    base = reference_summary[["scope", *metric_cols]].copy()
    selected = selected_summary[["scope", *metric_cols]].copy()
    merged = base.merge(selected, on="scope", suffixes=("_reference", "_selected"))
    for col in metric_cols:
        merged[f"{col}_delta"] = merged[f"{col}_selected"] - merged[f"{col}_reference"]
    return merged


def status_summary(panel_df: pd.DataFrame) -> pd.DataFrame:
    status = np.full(len(panel_df), "TN", dtype=object)
    y = panel_df["y_true"].to_numpy(dtype=int)
    pred = panel_df["prior_aware_y_pred"].to_numpy(dtype=int)
    status[(y == 1) & (pred == 1)] = "TP"
    status[(y == 0) & (pred == 1)] = "FP"
    status[(y == 1) & (pred == 0)] = "FN"
    tmp = panel_df.copy()
    tmp["status"] = status
    profile_cols = [col for col in base_profile_columns(panel_df) if "missing" in col or col in {"base_prob", "base_abs_margin"}]
    return (
        tmp.groupby("status")
        .agg(
            rows=("y_true", "size"),
            positive_rate=("y_true", "mean"),
            base_prob_mean=("base_prob", "mean"),
            base_abs_margin_mean=("base_abs_margin", "mean"),
            **{f"{col}_mean": (col, "mean") for col in profile_cols if col not in {"base_prob", "base_abs_margin"}},
        )
        .reset_index()
        .sort_values("status")
    )


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    view = df[columns].copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: f"{x:.6f}")
    return view.to_markdown(index=False)


def write_notes(
    output_dir: Path,
    reference_run: Path,
    decisions: list[dict[str, Any]],
    panel_scores: pd.DataFrame,
    comparison: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    decision_df = pd.DataFrame(decisions)
    score_cols = [
        "panel",
        "candidate",
        "method",
        "source",
        "f1_prior_80",
        "mcc_prior_80",
        "f1",
        "mcc",
        "specificity",
        "recall",
        "fp",
        "fn",
    ]
    top_scores = (
        panel_scores[~panel_scores["candidate"].eq(BASELINE_CANDIDATE)]
        .sort_values(["panel", "f1_prior_80", "mcc_prior_80"], ascending=[True, False, False])
        .groupby("panel")
        .head(8)
    )
    comparison_view = comparison[comparison["scope"].isin(["macro_equal_panel", "pooled_all_rows", "master", "pah"])]

    lines = [
        f"# Error Region Exploration - {output_dir.name}",
        "",
        "## Scope",
        "",
        f"- Reference run: `{reference_run.relative_to(ROOT) if reference_run.is_relative_to(ROOT) else reference_run}`",
        f"- Panels explored: `{args.panels}`",
        "- Method families: direct meta classifiers, probability/rank blends, uncertainty-band overlays, FP/FN risk shifts.",
        "- Fold safety: each OOF correction is trained only on non-validation folds from the same panel.",
        f"- Primary simulated prior: `{args.primary_prior:.2f}` positive class.",
        "",
        "## Decision",
        "",
        markdown_table(
            decision_df,
            [
                "panel",
                "recommendation",
                "selected_candidate",
                "f1_prior_80_delta",
                "mcc_prior_80_delta",
                "specificity_delta",
                "fp_delta",
                "fn_delta",
            ],
        ),
        "",
        "## Best Candidate Shortlist",
        "",
        markdown_table(top_scores, score_cols),
        "",
        "## Combined Delta vs Reference",
        "",
        markdown_table(
            comparison_view,
            [
                "scope",
                "f1_reference",
                "f1_selected",
                "f1_delta",
                "f1_prior_80_reference",
                "f1_prior_80_selected",
                "f1_prior_80_delta",
                "mcc_prior_80_delta",
                "specificity_delta",
                "fp_delta",
                "fn_delta",
            ],
        ),
        "",
        "## Interpretation",
        "",
        "This run is exploratory. A promoted candidate should still be treated as a registry milestone only if the delta is stable under the selected guardrails and does not create an unacceptable FN increase.",
        "",
    ]
    (output_dir / "experiment_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    priors = parse_float_list(args.priors)
    if args.primary_prior not in priors:
        priors = sorted(set([*priors, args.primary_prior]))
    blend_weights = parse_float_list(args.blend_weights)
    risk_weights = parse_float_list(args.risk_weights)
    overlay_weights = parse_float_list(args.overlay_weights)
    overlay_bands = parse_bands(args.overlay_bands)

    frames = load_frames()
    panels = parse_panels(args.panels, sorted(frames))
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    output_dir = ROOT / "analysis" / f"{safe_slug(args.github_login)}_{timestamp}_error_region_exploration"
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    reference_run = Path(args.reference_run).resolve()
    reference = load_reference_predictions(reference_run)
    reference_summary = summarize_selected(reference, priors)

    specs = [
        ModelSpec(spec.name, spec.model_type, spec.feature_mode, spec.target_mode, args.top_k if spec.top_k else 0)
        for spec in DEFAULT_MODEL_SPECS
    ]
    all_oof: list[pd.DataFrame] = []
    all_scores: list[pd.DataFrame] = []
    all_frontiers: list[pd.DataFrame] = []
    status_rows: list[pd.DataFrame] = []
    decisions: list[dict[str, Any]] = []
    prob_maps: dict[str, dict[str, np.ndarray]] = {}

    for panel in panels:
        print(f"Exploring panel: {panel}")
        enriched = panel_frame(frames, reference, panel)
        status = status_summary(enriched)
        status.insert(0, "panel", panel)
        status_rows.append(status)

        oof = oof_model_predictions(panel, enriched, specs, args.seed, args.top_k)
        candidates = build_candidate_probabilities(
            oof,
            specs,
            blend_weights=blend_weights,
            risk_weights=risk_weights,
            overlay_weights=overlay_weights,
            overlay_bands=overlay_bands,
        )
        scores, frontier, prob_by_candidate = evaluate_panel_candidates(
            panel,
            oof,
            candidates,
            priors=priors,
            primary_prior=args.primary_prior,
        )
        scores.insert(0, "panel", panel)
        frontier.insert(0, "panel", panel)
        decision = choose_panel_candidate(scores, panel, args.primary_prior)
        decisions.append(decision)
        prob_maps[panel] = prob_by_candidate

        oof.insert(0, "panel", panel)
        all_oof.append(oof)
        all_scores.append(scores)
        all_frontiers.append(frontier)

    panel_scores = pd.concat(all_scores, ignore_index=True)
    selected_predictions_df = build_selected_predictions(reference, panel_scores, decisions, prob_maps)
    selected_summary = summarize_selected(selected_predictions_df, priors)
    comparison = comparison_to_reference(reference_summary, selected_summary)

    pd.concat(all_oof, ignore_index=True).to_csv(output_dir / "exploration_oof_predictions.csv", index=False)
    panel_scores.to_csv(output_dir / "exploration_candidate_scores.csv", index=False)
    frontier_df = pd.concat(all_frontiers, ignore_index=True)
    if args.max_threshold_rows_per_candidate and args.max_threshold_rows_per_candidate > 0:
        frontier_df = (
            frontier_df.sort_values(["panel", "candidate", prior_col("f1", args.primary_prior)], ascending=[True, True, False])
            .groupby(["panel", "candidate"])
            .head(args.max_threshold_rows_per_candidate)
        )
    frontier_df.to_csv(output_dir / "exploration_threshold_frontier.csv", index=False)
    pd.concat(status_rows, ignore_index=True).to_csv(output_dir / "error_status_profile.csv", index=False)
    selected_predictions_df.to_csv(output_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(output_dir / "selected_summary.csv", index=False)
    selected_summary.to_csv(output_dir / "results_summary.csv", index=False)
    comparison.to_csv(output_dir / "comparison_to_reference.csv", index=False)
    pd.DataFrame(decisions).to_csv(output_dir / "panel_decisions.csv", index=False)

    params = {
        "run_type": "error_region_exploration",
        "reference_run": str(reference_run.relative_to(ROOT)) if reference_run.is_relative_to(ROOT) else str(reference_run),
        "panels": panels,
        "primary_prior": args.primary_prior,
        "priors": priors,
        "seed": args.seed,
        "top_k": args.top_k,
        "blend_weights": blend_weights,
        "risk_weights": risk_weights,
        "overlay_weights": overlay_weights,
        "overlay_bands": overlay_bands,
        "model_specs": [spec.__dict__ for spec in specs],
        "decisions": decisions,
    }
    (output_dir / "model_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (output_dir / "exploration_decision_summary.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    write_notes(output_dir, reference_run, decisions, panel_scores, comparison, args)

    print(f"Wrote error-region exploration: {output_dir}")
    print(json.dumps({"output_dir": str(output_dir), "decisions": decisions}, indent=2))


if __name__ == "__main__":
    main()
