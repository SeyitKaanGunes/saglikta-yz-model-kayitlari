from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from score_lift_experiments import PANEL_NAMES, fit_catboost
from teknofest_report_pipeline import (
    DATASET_ORDER,
    ID_COL,
    REPEAT_SEEDS,
    SEED,
    TARGET_COL,
    discover_input_files,
    feature_columns,
    infer_categorical_columns,
    infer_missing_indicator_columns,
    read_inputs,
)


THRESHOLD_GRID = np.round(np.arange(0.05, 0.950001, 0.01), 6)
OFFICIAL_RATIOS = {
    "MASTER": 6.0,
    "KANSER": 5.0,
    "PAH": 2.5,
    "CFTR": 5.0,
}
BASELINE_LEGACY_OBJECTIVE = 0.8629


@dataclass(frozen=True)
class PerfectionCandidate:
    name: str
    missing_strategy: str
    params: dict[str, Any]
    use_aggregates: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TEKNOFEST perfection experiments with official-like validation."
    )
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/perfection"), type=Path)
    parser.add_argument("--screen-candidates", default=10, type=int)
    parser.add_argument("--repeats", default=10, type=int)
    parser.add_argument("--top-models", default=5, type=int)
    parser.add_argument("--test-size", default=0.20, type=float)
    return parser.parse_args()


def labels_at_threshold(y_score: np.ndarray, threshold: float) -> np.ndarray:
    return (y_score >= threshold).astype(int)


def safe_auc(metric_func, y_true: pd.Series, y_score: np.ndarray) -> float | None:
    if pd.Series(y_true).nunique() < 2:
        return None
    return float(metric_func(y_true, y_score))


def best_threshold(
    y_true: pd.Series,
    y_score: np.ndarray,
    metric: str,
) -> tuple[float, float]:
    best: tuple[float, float, float] | None = None
    for threshold in THRESHOLD_GRID:
        y_pred = labels_at_threshold(y_score, float(threshold))
        if metric == "f1":
            value = f1_score(y_true, y_pred, zero_division=0)
            tie = recall_score(y_true, y_pred, zero_division=0)
        elif metric == "mcc":
            value = matthews_corrcoef(y_true, y_pred)
            tie = f1_score(y_true, y_pred, zero_division=0)
        else:
            raise ValueError(f"Unknown threshold metric: {metric}")
        candidate = (value, tie, -abs(float(threshold) - 0.5))
        if best is None or candidate > best:
            best = candidate
            best_threshold_value = float(threshold)
    assert best is not None
    return best_threshold_value, best[0]


def score_row(
    candidate: str,
    dataset: str,
    split_name: str,
    threshold_mode: str,
    train_rows: int,
    y_true: pd.Series,
    y_score: np.ndarray,
    threshold: float,
    extra: dict[str, Any],
) -> dict[str, Any]:
    y_pred = labels_at_threshold(y_score, threshold)
    row = {
        "candidate": candidate,
        "dataset": dataset,
        "split_name": split_name,
        "threshold_mode": threshold_mode,
        "train_rows": int(train_rows),
        "eval_rows": int(len(y_true)),
        "label_0": int((pd.Series(y_true) == 0).sum()),
        "label_1": int((pd.Series(y_true) == 1).sum()),
        "threshold": float(threshold),
        "accuracy": float((y_pred == np.asarray(y_true)).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "pr_auc": safe_auc(average_precision_score, y_true, y_score),
        "roc_auc": safe_auc(roc_auc_score, y_true, y_score),
    }
    row.update(extra)
    return row


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in df[columns].to_dict("records"):
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def numeric_group(col: str) -> str:
    if "_" not in col:
        return "OTHER"
    return col.split("_", 1)[0]


def schema_missing_flag_cols(
    raw_frames: dict[str, pd.DataFrame],
    numeric_cols: list[str],
    strategy: str,
) -> set[str]:
    missing_rates = {
        col: np.mean(
            [
                raw_frames[name][col].isna().mean()
                for name in DATASET_ORDER
            ]
        )
        for col in numeric_cols
    }
    if strategy in {"zero_plus_missing_flags", "nan_plus_missing_flags"}:
        return {col for col in numeric_cols if missing_rates[col] > 0}
    if strategy == "high_missing_flags":
        return {col for col in numeric_cols if missing_rates[col] >= 0.35}
    if strategy == "group_fill_flags":
        return {
            col
            for col in numeric_cols
            if missing_rates[col] > 0 and numeric_group(col) in {"AL", "EK"}
        }
    return set()


def numeric_fill_values(
    raw_frames: dict[str, pd.DataFrame],
    numeric_cols: list[str],
    indicator_cols: list[str],
    strategy: str,
) -> dict[str, float | None]:
    fills: dict[str, float | None] = {}
    master = raw_frames["MASTER"]
    indicators = set(indicator_cols)
    for col in numeric_cols:
        if strategy in {"catboost_nan", "nan_plus_missing_flags"}:
            fills[col] = None
        elif col in indicators:
            fills[col] = 1.0
        elif strategy == "group_fill_flags" and numeric_group(col) == "EK":
            median = pd.to_numeric(master[col], errors="coerce").median()
            fills[col] = 0.0 if pd.isna(median) else float(median)
        else:
            fills[col] = 0.0
    return fills


def aggregate_feature_names(use_aggregates: bool) -> tuple[list[str], list[str]]:
    if not use_aggregates:
        return [], []
    numeric_names = [
        "FE_AL_mean",
        "FE_AL_min",
        "FE_AL_max",
        "FE_AL_std",
        "FE_AL_nonzero_count",
        "FE_AL_missing_count",
        "FE_EK_mean",
        "FE_EK_min",
        "FE_EK_max",
        "FE_EK_std",
        "FE_row_missing_rate",
        "FE_row_zero_rate",
        "FE_CAT_missing_count",
    ]
    categorical_names = ["FE_AA_transition_pair"]
    return numeric_names, categorical_names


def add_aggregate_columns(
    raw: pd.DataFrame,
    columns: dict[str, Any],
    numeric_cols: list[str],
    categorical_cols: list[str],
    use_aggregates: bool,
) -> None:
    if not use_aggregates:
        return
    al_cols = [col for col in numeric_cols if col.startswith("AL_")]
    ek_cols = [col for col in numeric_cols if col.startswith("EK_")]
    numeric_matrix = raw[numeric_cols].apply(pd.to_numeric, errors="coerce")

    def add_stats(prefix: str, cols: list[str], include_missing: bool) -> None:
        if not cols:
            columns[f"FE_{prefix}_mean"] = 0.0
            columns[f"FE_{prefix}_min"] = 0.0
            columns[f"FE_{prefix}_max"] = 0.0
            columns[f"FE_{prefix}_std"] = 0.0
            if include_missing:
                columns[f"FE_{prefix}_nonzero_count"] = 0.0
                columns[f"FE_{prefix}_missing_count"] = 0.0
            return
        matrix = raw[cols].apply(pd.to_numeric, errors="coerce")
        columns[f"FE_{prefix}_mean"] = matrix.mean(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_min"] = matrix.min(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_max"] = matrix.max(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_std"] = matrix.std(axis=1).fillna(0.0).astype(float)
        if include_missing:
            columns[f"FE_{prefix}_nonzero_count"] = (
                matrix.fillna(0.0).ne(0.0).sum(axis=1).astype(float)
            )
            columns[f"FE_{prefix}_missing_count"] = matrix.isna().sum(axis=1).astype(float)

    add_stats("AL", al_cols, include_missing=True)
    add_stats("EK", ek_cols, include_missing=False)
    columns["FE_row_missing_rate"] = numeric_matrix.isna().mean(axis=1).astype(float)
    columns["FE_row_zero_rate"] = numeric_matrix.fillna(0.0).eq(0.0).mean(axis=1).astype(float)

    cat_missing = pd.DataFrame(index=raw.index)
    for col in categorical_cols:
        cat_missing[col] = raw[col].isna() | (raw[col].astype("string") == "")
    columns["FE_CAT_missing_count"] = cat_missing.sum(axis=1).astype(float)
    if "AA_1" in raw.columns and "AA_2" in raw.columns:
        aa_1 = raw["AA_1"].astype("string").fillna("NA")
        aa_2 = raw["AA_2"].astype("string").fillna("NA")
        columns["FE_AA_transition_pair"] = (aa_1 + ">" + aa_2).astype(str)
    else:
        columns["FE_AA_transition_pair"] = "NA>NA"


def preprocess_frame(
    raw: pd.DataFrame,
    base_features: list[str],
    categorical_cols: list[str],
    numeric_cols: list[str],
    indicator_cols: list[str],
    missing_flag_cols: set[str],
    fill_values: dict[str, float | None],
    use_aggregates: bool,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    categorical = set(categorical_cols)
    columns: dict[str, Any] = {ID_COL: raw[ID_COL].astype(str)}
    features: list[str] = []
    output_cats: list[str] = []

    for col in base_features:
        features.append(col)
        if col in categorical:
            values = raw[col].astype("string").fillna("NA")
            values = values.replace({"": "NA", "<NA>": "NA"})
            columns[col] = values.astype(str)
            output_cats.append(col)
        else:
            values = pd.to_numeric(raw[col], errors="coerce")
            fill_value = fill_values[col]
            if fill_value is None:
                columns[col] = values.astype(float)
            else:
                columns[col] = values.fillna(fill_value).astype(float)
            if col in missing_flag_cols:
                flag_col = f"{col}__missing"
                features.append(flag_col)
                columns[flag_col] = values.isna().astype(float)

    add_aggregate_columns(raw, columns, numeric_cols, categorical_cols, use_aggregates)
    aggregate_numeric, aggregate_cats = aggregate_feature_names(use_aggregates)
    features.extend(aggregate_numeric)
    features.extend(aggregate_cats)
    output_cats.extend(aggregate_cats)

    columns[TARGET_COL] = pd.to_numeric(raw[TARGET_COL], errors="raise").astype(int)
    return pd.DataFrame(columns, index=raw.index), features, output_cats


def build_feature_frames(
    raw_frames: dict[str, pd.DataFrame],
    base_features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    strategy: str,
    use_aggregates: bool,
) -> tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, Any]]:
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    missing_flags = schema_missing_flag_cols(raw_frames, numeric_cols, strategy)
    fills = numeric_fill_values(raw_frames, numeric_cols, indicator_cols, strategy)
    processed: dict[str, pd.DataFrame] = {}
    output_features: list[str] | None = None
    output_cats: list[str] | None = None
    for name in DATASET_ORDER:
        frame, features, cats = preprocess_frame(
            raw_frames[name],
            base_features,
            categorical_cols,
            numeric_cols,
            indicator_cols,
            missing_flags,
            fills,
            use_aggregates,
        )
        processed[name] = frame
        if output_features is None:
            output_features = features
            output_cats = cats
        elif features != output_features:
            raise ValueError(f"Feature mismatch for {strategy} aggregates={use_aggregates}")
    schema = {
        "id_column": ID_COL,
        "target_column": TARGET_COL,
        "base_feature_columns": base_features,
        "feature_columns": output_features or [],
        "categorical_columns": output_cats or [],
        "numeric_missing_indicator_columns": indicator_cols,
        "derived_missing_flag_columns": [f"{col}__missing" for col in sorted(missing_flags)],
        "missing_strategy": strategy,
        "use_aggregates": use_aggregates,
        "numeric_fill_values": fills,
        "aggregate_features": {
            "numeric": aggregate_feature_names(use_aggregates)[0],
            "categorical": aggregate_feature_names(use_aggregates)[1],
        },
    }
    return processed, output_features or [], output_cats or [], schema


def balanced_split(df: pd.DataFrame, seed: int, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[TARGET_COL],
    )


def benign_heavy_split(
    df: pd.DataFrame,
    seed: int,
    neg_to_pos_ratio: float,
    max_neg: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    pos_idx = df.index[df[TARGET_COL] == 1].to_numpy()
    neg_idx = df.index[df[TARGET_COL] == 0].to_numpy()
    if len(pos_idx) < 4 or len(neg_idx) < 4:
        return balanced_split(df, seed, 0.2)
    max_valid_neg = max(1, len(neg_idx) - 2)
    target_neg = int(round(len(neg_idx) * 0.65))
    if max_neg is not None:
        target_neg = min(target_neg, max_neg)
    valid_neg_count = min(max_valid_neg, max(1, target_neg))
    valid_pos_count = int(round(valid_neg_count / neg_to_pos_ratio))
    valid_pos_count = min(max(1, valid_pos_count), len(pos_idx) - 2)
    valid_neg = rng.choice(neg_idx, size=valid_neg_count, replace=False)
    valid_pos = rng.choice(pos_idx, size=valid_pos_count, replace=False)
    valid_idx = np.concatenate([valid_neg, valid_pos])
    train_idx = df.index.difference(valid_idx)
    return df.loc[train_idx].copy(), df.loc[valid_idx].sample(frac=1.0, random_state=seed).copy()


def evaluate_scores(
    candidate: PerfectionCandidate,
    split_name: str,
    dataset: str,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    seed: int,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, float]]:
    model = fit_catboost(
        train_df,
        valid_df,
        features,
        categorical_cols,
        candidate.params,
        seed=seed,
    )
    score = model.predict_proba(valid_df[features])[:, 1]
    f1_threshold, _ = best_threshold(valid_df[TARGET_COL], score, "f1")
    mcc_threshold, _ = best_threshold(valid_df[TARGET_COL], score, "mcc")
    extra = {
        "missing_strategy": candidate.missing_strategy,
        "model_type": "CatBoost",
        "use_aggregates": candidate.use_aggregates,
        "seed": seed,
    }
    rows = [
        score_row(
            candidate.name,
            dataset,
            split_name,
            "default_0_5",
            len(train_df),
            valid_df[TARGET_COL],
            score,
            0.5,
            extra,
        ),
        score_row(
            candidate.name,
            dataset,
            split_name,
            "f1_tuned",
            len(train_df),
            valid_df[TARGET_COL],
            score,
            f1_threshold,
            extra,
        ),
        score_row(
            candidate.name,
            dataset,
            split_name,
            "mcc_tuned",
            len(train_df),
            valid_df[TARGET_COL],
            score,
            mcc_threshold,
            extra,
        ),
    ]
    return rows, score, {"f1": f1_threshold, "mcc": mcc_threshold}


def candidate_grid(limit: int) -> list[PerfectionCandidate]:
    base = [
        PerfectionCandidate(
            "regularized_depth5_zero_flags",
            "zero_plus_missing_flags",
            {"iterations": 1000, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 8, "random_strength": 1.5, "bagging_temperature": 0.5},
            False,
        ),
        PerfectionCandidate(
            "regularized_depth5_zero_flags_agg",
            "zero_plus_missing_flags",
            {"iterations": 1000, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 8, "random_strength": 1.5, "bagging_temperature": 0.5},
            True,
        ),
        PerfectionCandidate(
            "fast_depth5_nan_flags_agg",
            "nan_plus_missing_flags",
            {"iterations": 700, "depth": 5, "learning_rate": 0.05, "l2_leaf_reg": 6, "random_strength": 1.5, "bagging_temperature": 1.0},
            True,
        ),
        PerfectionCandidate(
            "long_depth6_native_nan",
            "catboost_nan",
            {"iterations": 1500, "depth": 6, "learning_rate": 0.025, "l2_leaf_reg": 6, "random_strength": 1.5, "bagging_temperature": 0.5},
            False,
        ),
        PerfectionCandidate(
            "high_missing_flags_depth4_agg",
            "high_missing_flags",
            {"iterations": 1000, "depth": 4, "learning_rate": 0.035, "l2_leaf_reg": 12, "random_strength": 0.5, "bagging_temperature": 1.0},
            True,
        ),
        PerfectionCandidate(
            "group_fill_depth5_agg",
            "group_fill_flags",
            {"iterations": 1000, "depth": 5, "learning_rate": 0.035, "l2_leaf_reg": 12, "random_strength": 1.5, "bagging_temperature": 0.5},
            True,
        ),
        PerfectionCandidate(
            "report_default_catboost_nan",
            "catboost_nan",
            {"iterations": 300, "depth": 6, "learning_rate": 0.05},
            False,
        ),
        PerfectionCandidate(
            "report_default_zero_flags",
            "zero_plus_missing_flags",
            {"iterations": 300, "depth": 6, "learning_rate": 0.05},
            False,
        ),
        PerfectionCandidate(
            "longer_depth6_catboost_nan",
            "catboost_nan",
            {"iterations": 900, "depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 3},
            False,
        ),
        PerfectionCandidate(
            "fast_depth5_nan_flags",
            "nan_plus_missing_flags",
            {"iterations": 500, "depth": 5, "learning_rate": 0.07, "l2_leaf_reg": 4},
            False,
        ),
    ]
    rng = np.random.default_rng(SEED)
    depths = [3, 4, 5, 6, 7]
    iterations = [700, 1000, 1500, 2200]
    learning_rates = [0.015, 0.025, 0.035, 0.05]
    l2s = [3, 6, 8, 12, 20]
    random_strengths = [0.5, 1.5, 3.0]
    bagging_temperatures = [0, 0.5, 1.0, 2.0]
    missing_strategies = [
        "zero_plus_missing_flags",
        "nan_plus_missing_flags",
        "high_missing_flags",
        "group_fill_flags",
    ]
    while len(base) < limit:
        strategy = str(rng.choice(missing_strategies))
        depth = int(rng.choice(depths))
        candidate = PerfectionCandidate(
            name=f"random_{len(base) + 1}_{strategy}_d{depth}",
            missing_strategy=strategy,
            params={
                "iterations": int(rng.choice(iterations)),
                "depth": depth,
                "learning_rate": float(rng.choice(learning_rates)),
                "l2_leaf_reg": float(rng.choice(l2s)),
                "random_strength": float(rng.choice(random_strengths)),
                "bagging_temperature": float(rng.choice(bagging_temperatures)),
            },
            use_aggregates=bool(rng.integers(0, 2)),
        )
        base.append(candidate)
    return base[:limit]


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for candidate, group in results.groupby("candidate"):
        def mean_f1(split: str, threshold_mode: str, datasets: set[str] | None = None) -> float:
            subset = group[
                (group["split_name"] == split) & (group["threshold_mode"] == threshold_mode)
            ]
            if datasets is not None:
                subset = subset[subset["dataset"].isin(datasets)]
            return float(subset["f1"].mean()) if not subset.empty else np.nan

        official_master = group[
            (group["dataset"] == "MASTER")
            & (group["split_name"] == "official_like_master")
            & (group["threshold_mode"] == "f1_tuned")
        ]
        balanced_master = group[
            (group["dataset"] == "MASTER")
            & (group["split_name"] == "balanced_like_train")
            & (group["threshold_mode"] == "f1_tuned")
        ]
        panel_external_default = group[
            (group["dataset"].isin(PANEL_NAMES))
            & (group["split_name"] == "panel_no_overlap")
            & (group["threshold_mode"] == "default_0_5")
        ]
        panel_internal = group[
            (group["dataset"].isin(PANEL_NAMES))
            & (group["split_name"] == "official_like_panels")
            & (group["threshold_mode"] == "f1_tuned")
        ]
        official_f1 = float(official_master["f1"].mean())
        official_mcc = float(official_master["mcc"].mean())
        balanced_f1 = float(balanced_master["f1"].mean())
        panel_external_f1 = float(panel_external_default["f1"].mean())
        panel_internal_f1 = float(panel_internal["f1"].mean())
        worst_panel_external = float(panel_external_default.groupby("dataset")["f1"].mean().min())
        legacy_objective = 0.5 * balanced_f1 + 0.5 * panel_external_f1
        selection_objective = (
            0.35 * official_f1
            + 0.25 * panel_external_f1
            + 0.20 * panel_internal_f1
            + 0.10 * balanced_f1
            + 0.10 * max(0.0, official_mcc)
        )
        rows.append(
            {
                "candidate": candidate,
                "model_type": group["model_type"].iloc[0],
                "missing_strategy": group["missing_strategy"].iloc[0],
                "use_aggregates": bool(group["use_aggregates"].iloc[0]),
                "balanced_master_f1": balanced_f1,
                "official_master_f1": official_f1,
                "official_master_mcc": official_mcc,
                "panel_external_default_mean_f1": panel_external_f1,
                "panel_internal_official_mean_f1": panel_internal_f1,
                "worst_panel_external_f1": worst_panel_external,
                "legacy_objective": legacy_objective,
                "selection_objective": selection_objective,
            }
        )
    return pd.DataFrame(rows).sort_values("selection_objective", ascending=False)


def rank_average(scores: list[np.ndarray]) -> np.ndarray:
    ranks = []
    for score in scores:
        ranks.append(pd.Series(score).rank(method="average", pct=True).to_numpy())
    return np.mean(ranks, axis=0)


def average_scores(scores: list[np.ndarray]) -> np.ndarray:
    return np.mean(scores, axis=0)


def make_one_hot_encoder() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=True)


def build_sklearn_pipeline(
    model_type: str,
    features: list[str],
    categorical_cols: list[str],
    seed: int,
) -> Pipeline:
    categorical = [col for col in categorical_cols if col in features]
    numeric = [col for col in features if col not in set(categorical)]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", make_one_hot_encoder(), categorical),
            ("num", "passthrough", numeric),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    if model_type == "LogisticRegression":
        estimator = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("scaler", StandardScaler(with_mean=False)),
                (
                    "model",
                    LogisticRegression(
                        C=0.5,
                        class_weight="balanced",
                        max_iter=2500,
                        random_state=seed,
                        solver="liblinear",
                    ),
                ),
            ]
        )
    elif model_type == "ExtraTrees":
        estimator = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=500,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    else:
        raise ValueError(f"Unknown sklearn model type: {model_type}")
    return estimator


def evaluate_sklearn_scores(
    candidate_name: str,
    model_type: str,
    split_name: str,
    dataset: str,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    seed: int,
) -> list[dict[str, Any]]:
    model = build_sklearn_pipeline(model_type, features, categorical_cols, seed)
    model.fit(train_df[features], train_df[TARGET_COL])
    score = model.predict_proba(valid_df[features])[:, 1]
    f1_threshold, _ = best_threshold(valid_df[TARGET_COL], score, "f1")
    mcc_threshold, _ = best_threshold(valid_df[TARGET_COL], score, "mcc")
    extra = {
        "missing_strategy": "zero_plus_missing_flags",
        "model_type": model_type,
        "use_aggregates": True,
        "seed": seed,
    }
    return [
        score_row(
            candidate_name,
            dataset,
            split_name,
            "default_0_5",
            len(train_df),
            valid_df[TARGET_COL],
            score,
            0.5,
            extra,
        ),
        score_row(
            candidate_name,
            dataset,
            split_name,
            "f1_tuned",
            len(train_df),
            valid_df[TARGET_COL],
            score,
            f1_threshold,
            extra,
        ),
        score_row(
            candidate_name,
            dataset,
            split_name,
            "mcc_tuned",
            len(train_df),
            valid_df[TARGET_COL],
            score,
            mcc_threshold,
            extra,
        ),
    ]


def score_full_sklearn_panel_no_overlap(
    candidate_name: str,
    model_type: str,
    master_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    seed: int,
) -> list[dict[str, Any]]:
    model = build_sklearn_pipeline(model_type, features, categorical_cols, seed)
    model.fit(master_df[features], master_df[TARGET_COL])
    score = model.predict_proba(panel_df[features])[:, 1]
    f1_threshold, _ = best_threshold(panel_df[TARGET_COL], score, "f1")
    mcc_threshold, _ = best_threshold(panel_df[TARGET_COL], score, "mcc")
    extra = {
        "missing_strategy": "zero_plus_missing_flags",
        "model_type": model_type,
        "use_aggregates": True,
        "seed": seed,
    }
    rows = []
    for threshold_mode, threshold in (
        ("default_0_5", 0.5),
        ("panel_f1_oracle", f1_threshold),
        ("panel_mcc_oracle", mcc_threshold),
    ):
        rows.append(
            score_row(
                candidate_name,
                str(panel_df.attrs.get("panel_name", "PANEL")),
                "panel_no_overlap",
                threshold_mode,
                len(master_df),
                panel_df[TARGET_COL],
                score,
                threshold,
                extra,
            )
        )
    return rows


def evaluate_ensemble_from_predictions(
    predictions: pd.DataFrame,
    candidate_names: list[str],
    ensemble_name: str,
    mode: str,
) -> pd.DataFrame:
    rows = []
    for (dataset, split_name, seed), group in predictions[
        predictions["candidate"].isin(candidate_names)
    ].groupby(["dataset", "split_name", "seed"]):
        y_true = group.groupby("row_key")["label"].first().sort_index()
        score_arrays = []
        for candidate in candidate_names:
            candidate_scores = (
                group[group["candidate"] == candidate]
                .set_index("row_key")
                .loc[y_true.index, "score"]
                .to_numpy()
            )
            score_arrays.append(candidate_scores)
        if mode == "average":
            score = average_scores(score_arrays)
        elif mode == "rank_average":
            score = rank_average(score_arrays)
        else:
            raise ValueError(mode)
        f1_threshold, _ = best_threshold(y_true, score, "f1")
        mcc_threshold, _ = best_threshold(y_true, score, "mcc")
        for threshold_mode, threshold in (
            ("default_0_5", 0.5),
            ("f1_tuned", f1_threshold),
            ("mcc_tuned", mcc_threshold),
        ):
            rows.append(
                score_row(
                    ensemble_name,
                    dataset,
                    split_name,
                    threshold_mode,
                    0,
                    y_true,
                    score,
                    threshold,
                    {
                        "missing_strategy": "mixed",
                        "model_type": f"Ensemble:{mode}",
                        "use_aggregates": True,
                        "seed": seed,
                    },
                )
            )
    return pd.DataFrame(rows)


def optional_dependency_status() -> list[dict[str, str]]:
    return [
        {
            "package": package,
            "available": str(importlib.util.find_spec(package) is not None),
            "role": "optional comparison model",
        }
        for package in ("lightgbm", "xgboost")
    ]


def train_full_candidate(
    candidate: PerfectionCandidate,
    raw_frames: dict[str, pd.DataFrame],
    base_features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    model_path: Path,
    schema_path: Path,
    training_seed: int = SEED,
) -> tuple[CatBoostClassifier, dict[str, Any], dict[str, pd.DataFrame], list[str]]:
    frames, features, cats, schema = build_feature_frames(
        raw_frames,
        base_features,
        categorical_cols,
        indicator_cols,
        candidate.missing_strategy,
        candidate.use_aggregates,
    )
    model = fit_catboost(
        frames["MASTER"],
        None,
        features,
        cats,
        candidate.params,
        seed=training_seed,
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    schema["catboost_params"] = candidate.params
    schema["candidate"] = candidate.name
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(schema_path, schema)
    return model, schema, frames, features


def per_seed_legacy_objectives(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    catboost = results[results["model_type"] == "CatBoost"]
    for (candidate, seed), group in catboost.groupby(["candidate", "seed"]):
        balanced = group[
            (group["dataset"] == "MASTER")
            & (group["split_name"] == "balanced_like_train")
            & (group["threshold_mode"] == "f1_tuned")
        ]
        panel_default = group[
            (group["dataset"].isin(PANEL_NAMES))
            & (group["split_name"] == "panel_no_overlap")
            & (group["threshold_mode"] == "default_0_5")
        ]
        if balanced.empty or panel_default.empty:
            continue
        balanced_f1 = float(balanced["f1"].mean())
        panel_f1 = float(panel_default["f1"].mean())
        rows.append(
            {
                "candidate": candidate,
                "seed": int(seed),
                "balanced_master_f1": balanced_f1,
                "panel_external_default_mean_f1": panel_f1,
                "legacy_objective": 0.5 * balanced_f1 + 0.5 * panel_f1,
            }
        )
    return pd.DataFrame(rows).sort_values("legacy_objective", ascending=False)


def median_threshold(
    results: pd.DataFrame,
    candidate: str,
    dataset: str,
    split_name: str,
    threshold_mode: str,
    fallback: float,
    seed: int | None = None,
) -> float:
    subset = results[
        (results["candidate"] == candidate)
        & (results["dataset"] == dataset)
        & (results["split_name"] == split_name)
        & (results["threshold_mode"] == threshold_mode)
    ]
    if seed is not None:
        subset = subset[subset["seed"] == seed]
    if subset.empty:
        return float(fallback)
    return float(subset["threshold"].median())


def panel_from_input_name(path: Path) -> str:
    name = path.name.upper()
    for panel in ("KANSER", "PAH", "CFTR", "MASTER"):
        if panel in name:
            return panel
    return "MASTER"


def run() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    metrics_dir = output_dir / "metrics"
    models_dir = output_dir / "models"
    schemas_dir = output_dir / "schemas"
    predictions_dir = output_dir / "predictions"
    for path in (metrics_dir, models_dir, schemas_dir, predictions_dir):
        path.mkdir(parents=True, exist_ok=True)

    raw_frames = read_inputs(discover_input_files(args.data_root.resolve()))
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)
    seeds = list(REPEAT_SEEDS[: args.repeats])
    candidates = candidate_grid(args.screen_candidates)

    all_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    schema_cache: dict[tuple[str, bool], tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, Any]]] = {}

    for candidate_index, candidate in enumerate(candidates, start=1):
        print(
            f"[{candidate_index}/{len(candidates)}] CatBoost {candidate.name} "
            f"({candidate.missing_strategy}, aggregates={candidate.use_aggregates})",
            flush=True,
        )
        cache_key = (candidate.missing_strategy, candidate.use_aggregates)
        if cache_key not in schema_cache:
            schema_cache[cache_key] = build_feature_frames(
                raw_frames,
                base_features,
                categorical_cols,
                indicator_cols,
                candidate.missing_strategy,
                candidate.use_aggregates,
            )
        frames, features, cats, _schema = schema_cache[cache_key]
        master_ids = set(frames["MASTER"][ID_COL])
        for seed in seeds:
            for split_name, splitter in (
                (
                    "balanced_like_train",
                    lambda df, s, name: balanced_split(df, s, args.test_size),
                ),
                (
                    "official_like_master",
                    lambda df, s, name: benign_heavy_split(df, s, OFFICIAL_RATIOS["MASTER"], max_neg=500),
                ),
            ):
                train_df, valid_df = splitter(frames["MASTER"], seed, "MASTER")
                rows, score, _thresholds = evaluate_scores(
                    candidate,
                    split_name,
                    "MASTER",
                    train_df,
                    valid_df,
                    features,
                    cats,
                    seed,
                )
                all_rows.extend(rows)
                prediction_rows.extend(
                    {
                        "candidate": candidate.name,
                        "dataset": "MASTER",
                        "split_name": split_name,
                        "seed": seed,
                        "row_key": str(idx),
                        "label": int(label),
                        "score": float(prob),
                    }
                    for idx, label, prob in zip(valid_df.index, valid_df[TARGET_COL], score)
                )

            for panel in PANEL_NAMES:
                train_df, valid_df = benign_heavy_split(
                    frames[panel],
                    seed,
                    OFFICIAL_RATIOS[panel],
                    max_neg=None,
                )
                rows, score, _thresholds = evaluate_scores(
                    candidate,
                    "official_like_panels",
                    panel,
                    train_df,
                    valid_df,
                    features,
                    cats,
                    seed,
                )
                all_rows.extend(rows)
                prediction_rows.extend(
                    {
                        "candidate": candidate.name,
                        "dataset": panel,
                        "split_name": "official_like_panels",
                        "seed": seed,
                        "row_key": str(idx),
                        "label": int(label),
                        "score": float(prob),
                    }
                    for idx, label, prob in zip(valid_df.index, valid_df[TARGET_COL], score)
                )

            full_model = fit_catboost(
                frames["MASTER"],
                None,
                features,
                cats,
                candidate.params,
                seed=seed,
            )
            for panel in PANEL_NAMES:
                panel_external = frames[panel][~frames[panel][ID_COL].isin(master_ids)].copy()
                score = full_model.predict_proba(panel_external[features])[:, 1]
                f1_threshold, _ = best_threshold(panel_external[TARGET_COL], score, "f1")
                mcc_threshold, _ = best_threshold(panel_external[TARGET_COL], score, "mcc")
                extra = {
                    "missing_strategy": candidate.missing_strategy,
                    "model_type": "CatBoost",
                    "use_aggregates": candidate.use_aggregates,
                    "seed": seed,
                }
                for mode, threshold in (
                    ("default_0_5", 0.5),
                    ("panel_f1_oracle", f1_threshold),
                    ("panel_mcc_oracle", mcc_threshold),
                ):
                    all_rows.append(
                        score_row(
                            candidate.name,
                            panel,
                            "panel_no_overlap",
                            mode,
                            len(frames["MASTER"]),
                            panel_external[TARGET_COL],
                            score,
                            threshold,
                            extra,
                        )
                    )
                prediction_rows.extend(
                    {
                        "candidate": candidate.name,
                        "dataset": panel,
                        "split_name": "panel_no_overlap",
                        "seed": seed,
                        "row_key": str(idx),
                        "label": int(label),
                        "score": float(prob),
                    }
                    for idx, label, prob in zip(panel_external.index, panel_external[TARGET_COL], score)
                )

    sklearn_frames, sklearn_features, sklearn_cats, _sklearn_schema = schema_cache.setdefault(
        ("zero_plus_missing_flags", True),
        build_feature_frames(
            raw_frames,
            base_features,
            categorical_cols,
            indicator_cols,
            "zero_plus_missing_flags",
            True,
        ),
    )
    sklearn_master_ids = set(sklearn_frames["MASTER"][ID_COL])
    for model_type, candidate_name in (
        ("LogisticRegression", "logistic_zero_flags_agg"),
        ("ExtraTrees", "extratrees_zero_flags_agg"),
    ):
        print(f"[baseline] {candidate_name}", flush=True)
        for seed in seeds:
            for split_name, splitter in (
                (
                    "balanced_like_train",
                    lambda df, s, name: balanced_split(df, s, args.test_size),
                ),
                (
                    "official_like_master",
                    lambda df, s, name: benign_heavy_split(df, s, OFFICIAL_RATIOS["MASTER"], max_neg=500),
                ),
            ):
                train_df, valid_df = splitter(sklearn_frames["MASTER"], seed, "MASTER")
                all_rows.extend(
                    evaluate_sklearn_scores(
                        candidate_name,
                        model_type,
                        split_name,
                        "MASTER",
                        train_df,
                        valid_df,
                        sklearn_features,
                        sklearn_cats,
                        seed,
                    )
                )
            for panel in PANEL_NAMES:
                train_df, valid_df = benign_heavy_split(
                    sklearn_frames[panel],
                    seed,
                    OFFICIAL_RATIOS[panel],
                    max_neg=None,
                )
                all_rows.extend(
                    evaluate_sklearn_scores(
                        candidate_name,
                        model_type,
                        "official_like_panels",
                        panel,
                        train_df,
                        valid_df,
                        sklearn_features,
                        sklearn_cats,
                        seed,
                    )
                )
                panel_external = sklearn_frames[panel][
                    ~sklearn_frames[panel][ID_COL].isin(sklearn_master_ids)
                ].copy()
                panel_external.attrs["panel_name"] = panel
                all_rows.extend(
                    score_full_sklearn_panel_no_overlap(
                        candidate_name,
                        model_type,
                        sklearn_frames["MASTER"],
                        panel_external,
                        sklearn_features,
                        sklearn_cats,
                        seed,
                    )
                )

    results = pd.DataFrame(all_rows)
    predictions = pd.DataFrame(prediction_rows)
    single_summary = summarize_results(results)

    catboost_summary = single_summary[single_summary["model_type"] == "CatBoost"]
    top_names = catboost_summary.head(args.top_models)["candidate"].tolist()
    ensemble_average = evaluate_ensemble_from_predictions(
        predictions,
        top_names,
        "top5_probability_average",
        "average",
    )
    ensemble_rank = evaluate_ensemble_from_predictions(
        predictions,
        top_names,
        "top5_rank_average",
        "rank_average",
    )
    all_results = pd.concat([results, ensemble_average, ensemble_rank], ignore_index=True)

    final_summary = summarize_results(all_results)
    final_summary.to_csv(metrics_dir / "candidate_summary.csv", index=False)
    all_results.to_csv(metrics_dir / "all_metrics.csv", index=False)
    legacy_seed_summary = per_seed_legacy_objectives(all_results)
    legacy_seed_summary.to_csv(metrics_dir / "legacy_seed_objectives.csv", index=False)
    pd.DataFrame(optional_dependency_status()).to_csv(
        metrics_dir / "optional_dependency_status.csv",
        index=False,
    )

    threshold_rows = []
    for candidate, group in all_results.groupby("candidate"):
        for dataset in ["MASTER", *PANEL_NAMES]:
            subset = group[group["dataset"] == dataset]
            if subset.empty:
                continue
            for split_name in subset["split_name"].unique():
                split_subset = subset[subset["split_name"] == split_name]
                best_f1 = split_subset.sort_values("f1", ascending=False).iloc[0]
                best_mcc = split_subset.sort_values("mcc", ascending=False).iloc[0]
                threshold_rows.append(
                    {
                        "candidate": candidate,
                        "dataset": dataset,
                        "split_name": split_name,
                        "best_f1_threshold_mode": best_f1["threshold_mode"],
                        "best_f1_threshold": best_f1["threshold"],
                        "best_f1": best_f1["f1"],
                        "best_mcc_threshold_mode": best_mcc["threshold_mode"],
                        "best_mcc_threshold": best_mcc["threshold"],
                        "best_mcc": best_mcc["mcc"],
                    }
                )
    thresholds_df = pd.DataFrame(threshold_rows)
    thresholds_df.to_csv(metrics_dir / "threshold_recommendations.csv", index=False)

    best_single_name = final_summary[final_summary["model_type"] == "CatBoost"].iloc[0]["candidate"]
    candidate_map = {candidate.name: candidate for candidate in candidates}
    best_single = candidate_map[best_single_name]
    best_model, best_schema, best_frames, best_features = train_full_candidate(
        best_single,
        raw_frames,
        base_features,
        categorical_cols,
        indicator_cols,
        models_dir / "best_single.cbm",
        schemas_dir / "best_single_schema.json",
    )
    best_legacy_info: dict[str, Any] = {}
    if not legacy_seed_summary.empty:
        best_legacy_row = legacy_seed_summary.iloc[0].to_dict()
        legacy_candidate_name = str(best_legacy_row["candidate"])
        legacy_seed = int(best_legacy_row["seed"])
        if legacy_candidate_name in candidate_map:
            legacy_model_path = models_dir / f"best_legacy_objective_seed{legacy_seed}.cbm"
            legacy_schema_path = schemas_dir / f"best_legacy_objective_seed{legacy_seed}_schema.json"
            _legacy_model, legacy_schema, _legacy_frames, _legacy_features = train_full_candidate(
                candidate_map[legacy_candidate_name],
                raw_frames,
                base_features,
                categorical_cols,
                indicator_cols,
                legacy_model_path,
                legacy_schema_path,
                training_seed=legacy_seed,
            )
            legacy_schema["training_seed"] = legacy_seed
            write_json(legacy_schema_path, legacy_schema)
            legacy_global_threshold = median_threshold(
                all_results,
                legacy_candidate_name,
                "MASTER",
                "official_like_master",
                "f1_tuned",
                0.5,
                seed=legacy_seed,
            )
            legacy_mcc_threshold = median_threshold(
                all_results,
                legacy_candidate_name,
                "MASTER",
                "official_like_master",
                "mcc_tuned",
                legacy_global_threshold,
                seed=legacy_seed,
            )
            legacy_panel_thresholds = {"MASTER": legacy_global_threshold}
            for panel in PANEL_NAMES:
                legacy_panel_thresholds[panel] = median_threshold(
                    all_results,
                    legacy_candidate_name,
                    panel,
                    "official_like_panels",
                    "f1_tuned",
                    legacy_global_threshold,
                    seed=legacy_seed,
                )
            legacy_policy = {
                "primary_threshold": 0.5,
                "global_threshold": legacy_global_threshold,
                "mcc_threshold": legacy_mcc_threshold,
                "panel_thresholds": legacy_panel_thresholds,
                "threshold_sources": {
                    "global_threshold": f"{legacy_candidate_name} seed {legacy_seed} MASTER official_like_master f1_tuned median",
                    "mcc_threshold": f"{legacy_candidate_name} seed {legacy_seed} MASTER official_like_master mcc_tuned median",
                    "panel_thresholds": f"{legacy_candidate_name} official_like_panels f1_tuned median; panel_no_overlap oracle labels are not used",
                },
                "oracle_threshold_note": "Rows named panel_f1_oracle and panel_mcc_oracle are diagnostic ablations only.",
            }
            legacy_policy_path = metrics_dir / f"best_legacy_objective_seed{legacy_seed}_threshold_policy.json"
            write_json(legacy_policy_path, legacy_policy)
            best_legacy_info = {
                "candidate": legacy_candidate_name,
                "seed": legacy_seed,
                "legacy_objective": float(best_legacy_row["legacy_objective"]),
                "model_path": str(legacy_model_path.relative_to(output_dir)),
                "schema_path": str(legacy_schema_path.relative_to(output_dir)),
                "threshold_policy_path": str(legacy_policy_path.relative_to(output_dir)),
            }

    export_candidate_names = [
        name for name in top_names if name in candidate_map
    ]
    panel_top_names: dict[str, list[str]] = {}
    for panel in PANEL_NAMES:
        panel_candidate_order = (
            all_results[
                (all_results["dataset"] == panel)
                & (all_results["split_name"] == "panel_no_overlap")
                & (all_results["threshold_mode"].isin(["default_0_5", "panel_f1_oracle"]))
                & (all_results["model_type"] == "CatBoost")
            ]
            .groupby("candidate")["f1"]
            .mean()
            .sort_values(ascending=False)
            .head(3)
            .index
            .tolist()
        )
        panel_top_names[panel] = panel_candidate_order
        export_candidate_names.extend(panel_candidate_order)
    export_candidate_names = list(dict.fromkeys(export_candidate_names))[: max(args.top_models + 6, 8)]

    manifest_entries = []
    for idx, name in enumerate(export_candidate_names):
        candidate = candidate_map[name]
        model_path = models_dir / f"ensemble_model_{idx}_{name}.cbm"
        schema_path = schemas_dir / f"ensemble_model_{idx}_{name}.json"
        _model, _schema, _frames, _features = train_full_candidate(
            candidate,
            raw_frames,
            base_features,
            categorical_cols,
            indicator_cols,
            model_path,
            schema_path,
        )
        manifest_entries.append(
            {
                "candidate": name,
                "model_path": str(model_path.relative_to(output_dir)),
                "schema_path": str(schema_path.relative_to(output_dir)),
                "weight": 1.0,
            }
        )

    global_threshold = median_threshold(
        all_results,
        best_single_name,
        "MASTER",
        "official_like_master",
        "f1_tuned",
        0.5,
    )
    mcc_threshold = median_threshold(
        all_results,
        best_single_name,
        "MASTER",
        "official_like_master",
        "mcc_tuned",
        global_threshold,
    )
    panel_thresholds = {"MASTER": global_threshold}
    for panel in PANEL_NAMES:
        panel_thresholds[panel] = median_threshold(
            all_results,
            best_single_name,
            panel,
            "official_like_panels",
            "f1_tuned",
            global_threshold,
        )

    manifest = {
        "base_dir": str(output_dir),
        "selection_summary": {
            "best_single_candidate": best_single_name,
            "best_legacy_objective": best_legacy_info,
            "top_global_candidates": top_names,
            "panel_top_candidates": panel_top_names,
        },
        "global_ensemble": {
            "mode": "average",
            "members": [
                entry for entry in manifest_entries if entry["candidate"] in top_names
            ],
        },
        "rank_ensemble": {
            "mode": "rank_average",
            "members": [
                entry for entry in manifest_entries if entry["candidate"] in top_names
            ],
        },
        "panel_ensembles": {
            panel: {
                "mode": "average",
                "members": [
                    entry for entry in manifest_entries if entry["candidate"] in panel_top_names[panel]
                ],
            }
            for panel in PANEL_NAMES
        },
        "threshold_policy": {
            "primary_threshold": 0.5,
            "global_threshold": global_threshold,
            "mcc_threshold": mcc_threshold,
            "panel_thresholds": panel_thresholds,
            "threshold_sources": {
                "global_threshold": "MASTER official_like_master f1_tuned median",
                "mcc_threshold": "MASTER official_like_master mcc_tuned median",
                "panel_thresholds": "same-panel official_like_panels f1_tuned median; panel_no_overlap oracle labels are not used for final thresholds",
            },
            "oracle_threshold_note": "Rows named panel_f1_oracle and panel_mcc_oracle are diagnostic ablations only.",
        },
    }
    write_json(output_dir / "ensemble_manifest.json", manifest)
    write_json(
        metrics_dir / "threshold_policy.json",
        manifest["threshold_policy"],
    )

    master_ids = set(best_frames["MASTER"][ID_COL])
    panel_prediction_frames = []
    for panel in PANEL_NAMES:
        panel_df = best_frames[panel].copy()
        panel_df["master_overlap"] = panel_df[ID_COL].isin(master_ids)
        scores = best_model.predict_proba(panel_df[best_features])[:, 1]
        panel_prediction_frames.append(
            pd.DataFrame(
                {
                    "panel": panel,
                    ID_COL: panel_df[ID_COL].to_numpy(),
                    "label": panel_df[TARGET_COL].to_numpy(),
                    "probability_pathogenic": scores,
                    "prediction": labels_at_threshold(scores, panel_thresholds[panel]),
                    "threshold_used": panel_thresholds[panel],
                    "master_overlap": panel_df["master_overlap"].to_numpy(),
                    "model_mode": "best_single",
                }
            )
        )
    panel_predictions = pd.concat(panel_prediction_frames, ignore_index=True)
    panel_predictions.to_csv(predictions_dir / "best_single_panel_predictions.csv", index=False)
    panel_predictions[~panel_predictions["master_overlap"]].to_csv(
        predictions_dir / "best_single_panel_predictions_no_overlap.csv",
        index=False,
    )

    summary_lines = [
        "# Perfection Experiment Summary",
        "",
        "Official-like validation, MCC tracking, aggregate features, panel thresholds, and ensemble manifests were generated.",
        "Panel no-overlap oracle thresholds are kept only as diagnostics; final thresholds come from official-like validation splits.",
        "",
        "## Best Candidates",
        "",
        markdown_table(
            final_summary.head(12),
            [
                "candidate",
                "model_type",
                "missing_strategy",
                "use_aggregates",
                "balanced_master_f1",
                "official_master_f1",
                "official_master_mcc",
                "panel_external_default_mean_f1",
                "panel_internal_official_mean_f1",
                "worst_panel_external_f1",
                "legacy_objective",
                "selection_objective",
            ],
        ),
        "",
        "## Exported Final Artifacts",
        "",
        f"- Best single: `{best_single_name}`",
        f"- Best single model: `{(models_dir / 'best_single.cbm').relative_to(output_dir)}`",
        *(
            [
                f"- Best legacy-objective checkpoint: `{best_legacy_info['model_path']}`",
                f"- Best legacy-objective score: `{best_legacy_info['legacy_objective']:.4f}` with `{best_legacy_info['candidate']}`, seed `{best_legacy_info['seed']}`",
            ]
            if best_legacy_info
            else []
        ),
        "- Ensemble manifest: `ensemble_manifest.json`",
        "- Prediction columns include `prediction`, `probability_pathogenic`, `threshold_used`, and `panel`.",
        "",
        "## Optional Dependencies",
        "",
        markdown_table(pd.DataFrame(optional_dependency_status()), ["package", "available", "role"]),
        "",
    ]
    (output_dir / "perfection_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"Perfection summary: {output_dir / 'perfection_summary.md'}")
    print(f"Candidate summary: {metrics_dir / 'candidate_summary.csv'}")
    print(f"Best single: {best_single_name}")


if __name__ == "__main__":
    run()
