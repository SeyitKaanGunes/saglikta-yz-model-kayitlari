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
from scipy.optimize import minimize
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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from perfection_experiments import (
    OFFICIAL_RATIOS,
    THRESHOLD_GRID,
    best_threshold,
    labels_at_threshold,
    markdown_table,
    numeric_fill_values,
    numeric_group,
    safe_auc,
    schema_missing_flag_cols,
    write_json,
)
from score_lift_experiments import PANEL_NAMES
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


BASELINE_LEADERBOARD_PROXY = 0.8637
BASELINE_OFFICIAL_LIKE_F1 = 0.5263
BASELINE_OFFICIAL_LIKE_MCC = 0.4449
SAMPLE_WEIGHT_COL = "__sample_weight"
PANEL_COL = "__panel"
SOURCE_PRIORITY_COL = "__source_priority"
MODEL_ID_COL = "model_id"
TARGET_ENCODING_SOURCES = [
    "AA_1",
    "AA_2",
    "FE_AA_transition_pair",
    "CAT_1",
    "CAT_2",
    "FE_CAT_pair",
]


@dataclass(frozen=True)
class ScoreCandidate:
    name: str
    model_type: str
    params: dict[str, Any]
    missing_strategy: str
    feature_recipe: str
    feature_subset: str
    training_pool: str
    use_target_encoding: bool
    sample_weight_mode: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggressive TEKNOFEST score maximization experiments."
    )
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/score_max"), type=Path)
    parser.add_argument("--screen-configs", default=120, type=int)
    parser.add_argument("--screen-seeds", default=5, type=int)
    parser.add_argument("--final-top-configs", default=20, type=int)
    parser.add_argument("--final-seeds", default=20, type=int)
    parser.add_argument("--ensemble-pool-size", default=50, type=int)
    parser.add_argument("--test-size", default=0.20, type=float)
    parser.add_argument(
        "--resume-screen-summary",
        default=None,
        type=Path,
        help="Skip screening and select final candidates from an existing screen_candidate_summary.csv.",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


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


def catboost_params(config: dict[str, Any], seed: int) -> dict[str, Any]:
    params = {
        "loss_function": "Logloss",
        "eval_metric": "F1",
        "auto_class_weights": "Balanced",
        "random_seed": seed,
        "verbose": False,
        "allow_writing_files": False,
    }
    params.update(config)
    return params


def fit_catboost_weighted(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None,
    features: list[str],
    categorical_cols: list[str],
    params: dict[str, Any],
    seed: int,
) -> CatBoostClassifier:
    cat_indices = [features.index(col) for col in categorical_cols if col in features]
    model = CatBoostClassifier(**catboost_params(params, seed))
    fit_kwargs: dict[str, Any] = {"cat_features": cat_indices}
    if SAMPLE_WEIGHT_COL in train_df.columns:
        fit_kwargs["sample_weight"] = train_df[SAMPLE_WEIGHT_COL].astype(float).to_numpy()
    if valid_df is not None:
        fit_kwargs["eval_set"] = (valid_df[features], valid_df[TARGET_COL])
        fit_kwargs["early_stopping_rounds"] = 80
        fit_kwargs["use_best_model"] = True
    model.fit(train_df[features], train_df[TARGET_COL], **fit_kwargs)
    return model


def score_aggregate_feature_names(recipe: str) -> tuple[list[str], list[str]]:
    if recipe == "none":
        return [], []
    basic_numeric = [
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
    basic_cats = ["FE_AA_transition_pair"]
    if recipe == "basic_agg":
        return basic_numeric, basic_cats
    extra_numeric = []
    for prefix in ("AL", "EK", "NUM"):
        extra_numeric.extend(
            [
                f"FE_{prefix}_median",
                f"FE_{prefix}_q25",
                f"FE_{prefix}_q75",
                f"FE_{prefix}_iqr",
                f"FE_{prefix}_zero_rate",
                f"FE_{prefix}_missing_rate",
            ]
        )
    extra_numeric.extend(["FE_row_missing_count", "FE_row_zero_count"])
    extra_cats = ["FE_CAT_pair", "FE_missing_pattern_hash"]
    return list(dict.fromkeys(basic_numeric + extra_numeric)), list(dict.fromkeys(basic_cats + extra_cats))


def add_score_features(
    raw: pd.DataFrame,
    columns: dict[str, Any],
    numeric_cols: list[str],
    categorical_cols: list[str],
    recipe: str,
) -> None:
    if recipe == "none":
        return
    al_cols = [col for col in numeric_cols if col.startswith("AL_")]
    ek_cols = [col for col in numeric_cols if col.startswith("EK_")]
    numeric_matrix = raw[numeric_cols].apply(pd.to_numeric, errors="coerce")

    def add_stats(prefix: str, cols: list[str], include_missing: bool) -> None:
        if not cols:
            matrix = pd.DataFrame(index=raw.index)
        else:
            matrix = raw[cols].apply(pd.to_numeric, errors="coerce")
        columns[f"FE_{prefix}_mean"] = matrix.mean(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_min"] = matrix.min(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_max"] = matrix.max(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_std"] = matrix.std(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_median"] = matrix.median(axis=1).fillna(0.0).astype(float)
        q25 = matrix.quantile(0.25, axis=1).fillna(0.0).astype(float)
        q75 = matrix.quantile(0.75, axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_q25"] = q25
        columns[f"FE_{prefix}_q75"] = q75
        columns[f"FE_{prefix}_iqr"] = (q75 - q25).astype(float)
        columns[f"FE_{prefix}_zero_rate"] = matrix.fillna(0.0).eq(0.0).mean(axis=1).fillna(0.0).astype(float)
        if include_missing:
            columns[f"FE_{prefix}_nonzero_count"] = matrix.fillna(0.0).ne(0.0).sum(axis=1).astype(float)
            columns[f"FE_{prefix}_missing_count"] = matrix.isna().sum(axis=1).astype(float)
            columns[f"FE_{prefix}_missing_rate"] = matrix.isna().mean(axis=1).fillna(0.0).astype(float)

    add_stats("AL", al_cols, include_missing=True)
    add_stats("EK", ek_cols, include_missing=True)
    add_stats("NUM", numeric_cols, include_missing=True)
    columns["FE_row_missing_rate"] = numeric_matrix.isna().mean(axis=1).astype(float)
    columns["FE_row_zero_rate"] = numeric_matrix.fillna(0.0).eq(0.0).mean(axis=1).astype(float)
    columns["FE_row_missing_count"] = numeric_matrix.isna().sum(axis=1).astype(float)
    columns["FE_row_zero_count"] = numeric_matrix.fillna(0.0).eq(0.0).sum(axis=1).astype(float)
    columns["FE_missing_pattern_hash"] = (
        "m"
        + columns["FE_row_missing_count"].astype(int).astype(str)
        + "_z"
        + columns["FE_row_zero_count"].astype(int).astype(str)
    )
    cat_missing = pd.DataFrame(index=raw.index)
    for col in categorical_cols:
        cat_missing[col] = raw[col].isna() | (raw[col].astype("string") == "")
    columns["FE_CAT_missing_count"] = cat_missing.sum(axis=1).astype(float)
    if "AA_1" in raw.columns and "AA_2" in raw.columns:
        columns["FE_AA_transition_pair"] = (
            raw["AA_1"].astype("string").fillna("NA")
            + ">"
            + raw["AA_2"].astype("string").fillna("NA")
        ).astype(str)
    else:
        columns["FE_AA_transition_pair"] = "NA>NA"
    if "CAT_1" in raw.columns and "CAT_2" in raw.columns:
        columns["FE_CAT_pair"] = (
            raw["CAT_1"].astype("string").fillna("NA")
            + "|"
            + raw["CAT_2"].astype("string").fillna("NA")
        ).astype(str)
    else:
        columns["FE_CAT_pair"] = "NA|NA"


def preprocess_frame(
    raw: pd.DataFrame,
    base_features: list[str],
    categorical_cols: list[str],
    numeric_cols: list[str],
    indicator_cols: list[str],
    missing_flag_cols: set[str],
    fill_values: dict[str, float | None],
    feature_recipe: str,
    panel_name: str,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    categorical = set(categorical_cols)
    columns: dict[str, Any] = {
        ID_COL: raw[ID_COL].astype(str),
        PANEL_COL: panel_name,
        SOURCE_PRIORITY_COL: 0 if panel_name == "MASTER" else 1,
    }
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
    add_score_features(raw, columns, numeric_cols, categorical_cols, feature_recipe)
    aggregate_numeric, aggregate_cats = score_aggregate_feature_names(feature_recipe)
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
    missing_strategy: str,
    feature_recipe: str,
) -> tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, Any]]:
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    missing_flags = schema_missing_flag_cols(raw_frames, numeric_cols, missing_strategy)
    fills = numeric_fill_values(raw_frames, numeric_cols, indicator_cols, missing_strategy)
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
            feature_recipe,
            name,
        )
        processed[name] = frame
        if output_features is None:
            output_features = features
            output_cats = cats
        elif features != output_features:
            raise ValueError(f"Feature mismatch for {missing_strategy}/{feature_recipe}")
    schema = {
        "id_column": ID_COL,
        "target_column": TARGET_COL,
        "base_feature_columns": base_features,
        "feature_columns": output_features or [],
        "categorical_columns": output_cats or [],
        "numeric_missing_indicator_columns": indicator_cols,
        "derived_missing_flag_columns": [f"{col}__missing" for col in sorted(missing_flags)],
        "missing_strategy": missing_strategy,
        "feature_recipe": feature_recipe,
        "numeric_fill_values": fills,
        "aggregate_features": {
            "numeric": score_aggregate_feature_names(feature_recipe)[0],
            "categorical": score_aggregate_feature_names(feature_recipe)[1],
        },
    }
    return processed, output_features or [], output_cats or [], schema


def dedup_by_variant(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values([SOURCE_PRIORITY_COL, PANEL_COL])
        .drop_duplicates(ID_COL, keep="first")
        .reset_index(drop=True)
    )


def build_training_pools(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    master = frames["MASTER"].copy()
    master[SAMPLE_WEIGHT_COL] = 1.0
    master_ids = set(master[ID_COL])
    panel_external = []
    panel_all = []
    for panel in PANEL_NAMES:
        panel_df = frames[panel].copy()
        panel_df[SAMPLE_WEIGHT_COL] = 1.35
        panel_all.append(panel_df)
        panel_external.append(panel_df[~panel_df[ID_COL].isin(master_ids)].copy())
    panel_external_df = pd.concat(panel_external, ignore_index=True)
    all_labeled = pd.concat([master, *panel_all], ignore_index=True)
    all_dedup = dedup_by_variant(all_labeled)
    panel_weighted = all_dedup.copy()
    panel_weighted[SAMPLE_WEIGHT_COL] = np.where(panel_weighted[PANEL_COL] == "MASTER", 1.0, 1.75)
    return {
        "master_only": master.reset_index(drop=True),
        "master_plus_panel_no_overlap": dedup_by_variant(pd.concat([master, panel_external_df], ignore_index=True)),
        "all_labeled_dedup": all_dedup,
        "panel_weighted_all_labeled": panel_weighted,
    }


def group_stratified_split(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    y = df[TARGET_COL].astype(int)
    groups = df[ID_COL].astype(str)
    train_idx, valid_idx = next(splitter.split(df, y, groups))
    return df.iloc[train_idx].copy(), df.iloc[valid_idx].copy()


def benign_heavy_validation(df: pd.DataFrame, seed: int, ratio: float, max_neg: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pos = df[df[TARGET_COL] == 1]
    neg = df[df[TARGET_COL] == 0]
    if len(pos) < 4 or len(neg) < 4:
        return group_stratified_split(df, seed)[1]
    valid_neg_count = min(len(neg) - 2, int(round(len(neg) * 0.65)))
    if max_neg is not None:
        valid_neg_count = min(valid_neg_count, max_neg)
    valid_pos_count = min(len(pos) - 2, max(1, int(round(valid_neg_count / ratio))))
    valid_neg_ids = rng.choice(neg[ID_COL].to_numpy(), size=valid_neg_count, replace=False)
    valid_pos_ids = rng.choice(pos[ID_COL].to_numpy(), size=valid_pos_count, replace=False)
    valid_ids = set(map(str, np.concatenate([valid_neg_ids, valid_pos_ids])))
    return df[df[ID_COL].astype(str).isin(valid_ids)].sample(frac=1.0, random_state=seed).copy()


def exclude_ids(df: pd.DataFrame, ids: set[str]) -> pd.DataFrame:
    return df[~df[ID_COL].astype(str).isin(ids)].copy()


def fit_te_maps(df: pd.DataFrame, source_cols: list[str], smoothing: float = 20.0) -> dict[str, Any]:
    prior = float(df[TARGET_COL].mean())
    features = []
    for source in source_cols:
        values = df[source].astype("string").fillna("NA").astype(str)
        stats = df.groupby(values, dropna=False)[TARGET_COL].agg(["sum", "count"])
        encoded = (stats["sum"] + prior * smoothing) / (stats["count"] + smoothing)
        features.append(
            {
                "source_column": source,
                "output_column": f"TE_{source}",
                "prior": prior,
                "smoothing": smoothing,
                "mapping": {str(k): float(v) for k, v in encoded.to_dict().items()},
            }
        )
    return {"prior": prior, "features": features}


def apply_te_maps(df: pd.DataFrame, te_maps: dict[str, Any]) -> pd.DataFrame:
    output = df.copy()
    for spec in te_maps.get("features", []):
        source = spec["source_column"]
        out_col = spec["output_column"]
        prior = float(spec.get("prior", te_maps.get("prior", 0.5)))
        mapping = spec.get("mapping", {})
        output[out_col] = (
            output[source].astype("string").fillna("NA").astype(str).map(mapping).fillna(prior).astype(float)
        )
    return output


def add_oof_target_encoding(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None,
    source_cols: list[str],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, Any], list[str]]:
    source_cols = [col for col in source_cols if col in train_df.columns]
    if not source_cols:
        return train_df.copy(), valid_df.copy() if valid_df is not None else None, {}, []
    train_encoded = train_df.copy()
    full_maps = fit_te_maps(train_df, source_cols)
    feature_names = [spec["output_column"] for spec in full_maps["features"]]
    for feature in feature_names:
        train_encoded[feature] = float(full_maps.get("prior", 0.5))
    class_counts = train_df[TARGET_COL].value_counts()
    n_splits = int(min(5, class_counts.min())) if len(class_counts) == 2 else 2
    if n_splits >= 2:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold_train_idx, fold_valid_idx in splitter.split(
            train_df,
            train_df[TARGET_COL].astype(int),
            train_df[ID_COL].astype(str),
        ):
            fold_maps = fit_te_maps(train_df.iloc[fold_train_idx], source_cols)
            fold_valid = apply_te_maps(train_df.iloc[fold_valid_idx], fold_maps)
            for feature in feature_names:
                train_encoded.iloc[fold_valid_idx, train_encoded.columns.get_loc(feature)] = fold_valid[feature].to_numpy()
    valid_encoded = apply_te_maps(valid_df, full_maps) if valid_df is not None else None
    return train_encoded, valid_encoded, full_maps, feature_names


def load_importance_order(path: Path) -> list[str]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    first_col = "feature" if "feature" in df.columns else df.columns[0]
    return df[first_col].astype(str).tolist()


def select_features(features: list[str], feature_subset: str, importance_order: list[str]) -> list[str]:
    if feature_subset == "all":
        return list(features)
    feature_set = set(features)
    engineered = [
        feature
        for feature in features
        if feature.startswith("FE_") or feature.startswith("TE_") or feature.endswith("__missing")
    ]
    protected = [
        feature
        for feature in features
        if feature.startswith("EK_") or feature.startswith("AA_") or feature.startswith("CAT_")
    ]
    if feature_subset.startswith("top"):
        k = int(feature_subset.removeprefix("top"))
        top = [feature for feature in importance_order if feature in feature_set][:k]
        selected = top + [feature for feature in engineered if feature in feature_set]
    elif feature_subset == "group_protected_top200":
        top = [feature for feature in importance_order if feature in feature_set][:200]
        selected = protected + top + engineered
    else:
        raise ValueError(f"Unknown feature subset: {feature_subset}")
    return [feature for feature in features if feature in set(selected)]


def prepare_train_valid(
    candidate: ScoreCandidate,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None,
    base_features: list[str],
    categorical_cols: list[str],
    importance_order: list[str],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str], list[str], dict[str, Any]]:
    features = list(base_features)
    schema_extra: dict[str, Any] = {}
    if candidate.use_target_encoding:
        train_df, valid_df, te_maps, te_features = add_oof_target_encoding(
            train_df,
            valid_df,
            TARGET_ENCODING_SOURCES,
            seed,
        )
        features.extend(te_features)
        schema_extra["target_encoding"] = te_maps
    else:
        train_df = train_df.copy()
        valid_df = valid_df.copy() if valid_df is not None else None
    selected_features = select_features(features, candidate.feature_subset, importance_order)
    selected_cats = [col for col in categorical_cols if col in selected_features]
    return train_df, valid_df, selected_features, selected_cats, schema_extra


def evaluation_rows(
    candidate: ScoreCandidate,
    model_id: str,
    dataset: str,
    split_name: str,
    train_rows: int,
    y_true: pd.Series,
    score: np.ndarray,
    seed: int,
    stage: str,
) -> list[dict[str, Any]]:
    f1_threshold, _ = best_threshold(y_true, score, "f1")
    mcc_threshold, _ = best_threshold(y_true, score, "mcc")
    extra = {
        MODEL_ID_COL: model_id,
        "model_type": candidate.model_type,
        "missing_strategy": candidate.missing_strategy,
        "feature_recipe": candidate.feature_recipe,
        "feature_subset": candidate.feature_subset,
        "training_pool": candidate.training_pool,
        "use_target_encoding": candidate.use_target_encoding,
        "sample_weight_mode": candidate.sample_weight_mode,
        "seed": seed,
        "stage": stage,
    }
    return [
        score_row(candidate.name, dataset, split_name, "default_0_5", train_rows, y_true, score, 0.5, extra),
        score_row(candidate.name, dataset, split_name, "f1_tuned", train_rows, y_true, score, f1_threshold, extra),
        score_row(candidate.name, dataset, split_name, "mcc_tuned", train_rows, y_true, score, mcc_threshold, extra),
    ]


def prediction_records(
    candidate: ScoreCandidate,
    model_id: str,
    dataset: str,
    split_name: str,
    valid_df: pd.DataFrame,
    score: np.ndarray,
    seed: int,
    stage: str,
) -> list[dict[str, Any]]:
    return [
        {
            MODEL_ID_COL: model_id,
            "candidate": candidate.name,
            "dataset": dataset,
            "split_name": split_name,
            "seed": seed,
            "stage": stage,
            "row_key": f"{dataset}:{split_name}:{seed}:{variant_id}",
            ID_COL: str(variant_id),
            "label": int(label),
            "score": float(prob),
        }
        for variant_id, label, prob in zip(valid_df[ID_COL], valid_df[TARGET_COL], score)
    ]


def evaluate_catboost_seed(
    candidate: ScoreCandidate,
    seed: int,
    stage: str,
    frames: dict[str, pd.DataFrame],
    pools: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    importance_order: list[str],
    include_panel_internal: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    pool = pools[candidate.training_pool]
    model_id = f"{candidate.name}__seed{seed}__{stage}"
    split_valids = {
        "balanced_like_train": group_stratified_split(frames["MASTER"], seed)[1],
        "official_like_master": benign_heavy_validation(
            frames["MASTER"],
            seed,
            OFFICIAL_RATIOS["MASTER"],
            max_neg=500,
        ),
    }
    for split_name, valid_df in split_valids.items():
        train_df = exclude_ids(pool, set(valid_df[ID_COL].astype(str)))
        train_prepared, valid_prepared, selected, cats, _schema_extra = prepare_train_valid(
            candidate,
            train_df,
            valid_df,
            features,
            categorical_cols,
            importance_order,
            seed,
        )
        model = fit_catboost_weighted(train_prepared, valid_prepared, selected, cats, candidate.params, seed)
        score = model.predict_proba(valid_prepared[selected])[:, 1]
        rows.extend(evaluation_rows(candidate, model_id, "MASTER", split_name, len(train_prepared), valid_prepared[TARGET_COL], score, seed, stage))
        predictions.extend(prediction_records(candidate, model_id, "MASTER", split_name, valid_prepared, score, seed, stage))

    master_ids = set(frames["MASTER"][ID_COL].astype(str))
    for panel in PANEL_NAMES:
        panel_external = frames[panel][~frames[panel][ID_COL].astype(str).isin(master_ids)].copy()
        train_df = exclude_ids(pool, set(panel_external[ID_COL].astype(str)))
        train_prepared, panel_prepared, selected, cats, _schema_extra = prepare_train_valid(
            candidate,
            train_df,
            panel_external,
            features,
            categorical_cols,
            importance_order,
            seed,
        )
        model = fit_catboost_weighted(train_prepared, None, selected, cats, candidate.params, seed)
        score = model.predict_proba(panel_prepared[selected])[:, 1]
        rows.extend(evaluation_rows(candidate, model_id, panel, "panel_no_overlap", len(train_prepared), panel_prepared[TARGET_COL], score, seed, stage))
        predictions.extend(prediction_records(candidate, model_id, panel, "panel_no_overlap", panel_prepared, score, seed, stage))

    if include_panel_internal:
        for panel in PANEL_NAMES:
            valid_df = benign_heavy_validation(frames[panel], seed, OFFICIAL_RATIOS[panel], max_neg=None)
            train_df = exclude_ids(pool, set(valid_df[ID_COL].astype(str)))
            train_prepared, valid_prepared, selected, cats, _schema_extra = prepare_train_valid(
                candidate,
                train_df,
                valid_df,
                features,
                categorical_cols,
                importance_order,
                seed,
            )
            model = fit_catboost_weighted(train_prepared, valid_prepared, selected, cats, candidate.params, seed)
            score = model.predict_proba(valid_prepared[selected])[:, 1]
            rows.extend(evaluation_rows(candidate, model_id, panel, "official_like_panels", len(train_prepared), valid_prepared[TARGET_COL], score, seed, stage))
            predictions.extend(prediction_records(candidate, model_id, panel, "official_like_panels", valid_prepared, score, seed, stage))
    return rows, predictions


def candidate_grid(limit: int) -> list[ScoreCandidate]:
    seed_candidates = [
        ScoreCandidate(
            "fast_depth5_nan_flags_scoremax",
            "CatBoost",
            {"iterations": 500, "depth": 5, "learning_rate": 0.07, "l2_leaf_reg": 4},
            "nan_plus_missing_flags",
            "score_max_stats",
            "all",
            "master_only",
            False,
            "none",
        ),
        ScoreCandidate(
            "group_fill_depth5_te_panelweighted",
            "CatBoost",
            {"iterations": 1000, "depth": 5, "learning_rate": 0.035, "l2_leaf_reg": 12, "random_strength": 1.5, "bagging_temperature": 0.5},
            "group_fill_flags",
            "score_max_stats",
            "group_protected_top200",
            "panel_weighted_all_labeled",
            True,
            "panel_weighted",
        ),
        ScoreCandidate(
            "regularized_depth5_te_all_labeled",
            "CatBoost",
            {"iterations": 1000, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 8, "random_strength": 1.5, "bagging_temperature": 0.5},
            "zero_plus_missing_flags",
            "score_max_stats",
            "top300",
            "all_labeled_dedup",
            True,
            "none",
        ),
        ScoreCandidate(
            "report_default_zero_panelpool",
            "CatBoost",
            {"iterations": 300, "depth": 6, "learning_rate": 0.05},
            "zero_plus_missing_flags",
            "basic_agg",
            "all",
            "master_plus_panel_no_overlap",
            False,
            "none",
        ),
    ]
    rng = np.random.default_rng(SEED)
    depths = [3, 4, 5, 6]
    iterations = [400, 500, 700, 1000]
    learning_rates = [0.015, 0.025, 0.035, 0.05, 0.07]
    l2s = [3, 6, 8, 12, 20, 30]
    random_strengths = [0.5, 1.5, 3.0]
    bagging_temperatures = [0, 0.5, 1.0, 2.0]
    missing_strategies = ["zero_plus_missing_flags", "nan_plus_missing_flags", "high_missing_flags", "group_fill_flags"]
    recipes = ["basic_agg", "score_max_stats"]
    subsets = ["all", "top300", "top200", "top100", "group_protected_top200"]
    pools = ["master_only", "master_plus_panel_no_overlap", "all_labeled_dedup", "panel_weighted_all_labeled"]
    while len(seed_candidates) < limit:
        strategy = str(rng.choice(missing_strategies))
        depth = int(rng.choice(depths))
        pool = str(rng.choice(pools))
        recipe = str(rng.choice(recipes))
        use_te = bool(rng.integers(0, 2)) and recipe == "score_max_stats"
        sample_weight = "panel_weighted" if pool == "panel_weighted_all_labeled" else "none"
        iterations_value = int(rng.choice(iterations))
        if depth == 6 and iterations_value > 700:
            iterations_value = 700
        if use_te and pool == "panel_weighted_all_labeled" and iterations_value > 500:
            iterations_value = 500
        seed_candidates.append(
            ScoreCandidate(
                name=f"random_{len(seed_candidates)+1}_{strategy}_{pool}_d{depth}",
                model_type="CatBoost",
                params={
                    "iterations": iterations_value,
                    "depth": depth,
                    "learning_rate": float(rng.choice(learning_rates)),
                    "l2_leaf_reg": float(rng.choice(l2s)),
                    "random_strength": float(rng.choice(random_strengths)),
                    "bagging_temperature": float(rng.choice(bagging_temperatures)),
                },
                missing_strategy=strategy,
                feature_recipe=recipe,
                feature_subset=str(rng.choice(subsets)),
                training_pool=pool,
                use_target_encoding=use_te,
                sample_weight_mode=sample_weight,
            )
        )
    return seed_candidates[:limit]


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for candidate, group in results.groupby("candidate"):
        official = group[
            (group["dataset"] == "MASTER")
            & (group["split_name"] == "official_like_master")
            & (group["threshold_mode"] == "f1_tuned")
        ]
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
        panel_internal = group[
            (group["dataset"].isin(PANEL_NAMES))
            & (group["split_name"] == "official_like_panels")
            & (group["threshold_mode"] == "f1_tuned")
        ]
        official_f1 = float(official["f1"].mean()) if not official.empty else np.nan
        official_mcc = float(official["mcc"].mean()) if not official.empty else np.nan
        official_pr_auc = float(official["pr_auc"].mean()) if not official.empty else np.nan
        balanced_f1 = float(balanced["f1"].mean()) if not balanced.empty else np.nan
        panel_f1 = float(panel_default["f1"].mean()) if not panel_default.empty else np.nan
        worst_panel_f1 = float(panel_default.groupby("dataset")["f1"].mean().min()) if not panel_default.empty else np.nan
        panel_internal_f1 = float(panel_internal["f1"].mean()) if not panel_internal.empty else np.nan
        leaderboard_proxy = 0.5 * balanced_f1 + 0.5 * panel_f1
        official_like_score = (
            0.45 * official_f1
            + 0.20 * max(0.0, official_mcc)
            + 0.20 * worst_panel_f1
            + 0.15 * official_pr_auc
        )
        rows.append(
            {
                "candidate": candidate,
                "model_type": group["model_type"].iloc[0],
                "training_pool": group["training_pool"].iloc[0],
                "missing_strategy": group["missing_strategy"].iloc[0],
                "feature_recipe": group["feature_recipe"].iloc[0],
                "feature_subset": group["feature_subset"].iloc[0],
                "use_target_encoding": bool(group["use_target_encoding"].iloc[0]),
                "balanced_master_f1": balanced_f1,
                "official_like_f1": official_f1,
                "official_like_mcc": official_mcc,
                "official_like_pr_auc": official_pr_auc,
                "panel_no_overlap_default_mean_f1": panel_f1,
                "panel_internal_official_mean_f1": panel_internal_f1,
                "worst_panel_f1": worst_panel_f1,
                "leaderboard_proxy": leaderboard_proxy,
                "official_like_score": official_like_score,
            }
        )
    return pd.DataFrame(rows).sort_values(["official_like_score", "leaderboard_proxy"], ascending=False)


def leaderboard_seed_objectives(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    catboost = results[results["model_type"] == "CatBoost"]
    for (candidate, seed), group in catboost.groupby(["candidate", "seed"]):
        balanced = group[
            (group["dataset"] == "MASTER")
            & (group["split_name"] == "balanced_like_train")
            & (group["threshold_mode"] == "f1_tuned")
        ]
        panel = group[
            (group["dataset"].isin(PANEL_NAMES))
            & (group["split_name"] == "panel_no_overlap")
            & (group["threshold_mode"] == "default_0_5")
        ]
        official = group[
            (group["dataset"] == "MASTER")
            & (group["split_name"] == "official_like_master")
            & (group["threshold_mode"] == "f1_tuned")
        ]
        if balanced.empty or panel.empty:
            continue
        balanced_f1 = float(balanced["f1"].mean())
        panel_f1 = float(panel["f1"].mean())
        rows.append(
            {
                "candidate": candidate,
                "seed": int(seed),
                "balanced_master_f1": balanced_f1,
                "panel_no_overlap_default_mean_f1": panel_f1,
                "official_like_f1": float(official["f1"].mean()) if not official.empty else np.nan,
                "official_like_mcc": float(official["mcc"].mean()) if not official.empty else np.nan,
                "leaderboard_proxy": 0.5 * balanced_f1 + 0.5 * panel_f1,
            }
        )
    return pd.DataFrame(rows).sort_values("leaderboard_proxy", ascending=False)


def rowwise_weighted_average(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(values)
    weighted_sum = np.nan_to_num(values, nan=0.0) @ weights
    denom = mask.astype(float) @ weights
    keep = denom > 0
    output = np.zeros(values.shape[0], dtype=float)
    output[keep] = weighted_sum[keep] / denom[keep]
    return output, keep


def ensemble_scores(predictions: pd.DataFrame, model_ids: list[str], weights: np.ndarray) -> pd.DataFrame:
    rows = []
    subset = predictions[predictions[MODEL_ID_COL].isin(model_ids)]
    for (dataset, split_name, seed, stage), group in subset.groupby(["dataset", "split_name", "seed", "stage"]):
        pivot = group.pivot_table(index="row_key", columns=MODEL_ID_COL, values="score", aggfunc="first")
        usable = [model_id for model_id in model_ids if model_id in pivot.columns]
        if not usable:
            continue
        y_true = group.groupby("row_key")["label"].first().loc[pivot.index]
        local_weights = np.asarray([weights[model_ids.index(model_id)] for model_id in usable], dtype=float)
        if local_weights.sum() <= 0:
            local_weights = np.ones(len(usable), dtype=float)
        local_weights = local_weights / local_weights.sum()
        score, keep = rowwise_weighted_average(pivot[usable].to_numpy(), local_weights)
        if not keep.any():
            continue
        y_true = y_true.iloc[np.flatnonzero(keep)]
        score = score[keep]
        f1_threshold, _ = best_threshold(y_true, score, "f1")
        mcc_threshold, _ = best_threshold(y_true, score, "mcc")
        for threshold_mode, threshold in (("default_0_5", 0.5), ("f1_tuned", f1_threshold), ("mcc_tuned", mcc_threshold)):
            rows.append(
                score_row(
                    "best_ensemble",
                    dataset,
                    split_name,
                    threshold_mode,
                    0,
                    y_true,
                    score,
                    threshold,
                    {
                        MODEL_ID_COL: "best_ensemble",
                        "model_type": "WeightedCatBoostEnsemble",
                        "missing_strategy": "mixed",
                        "feature_recipe": "mixed",
                        "feature_subset": "mixed",
                        "training_pool": "mixed",
                        "use_target_encoding": True,
                        "sample_weight_mode": "mixed",
                        "seed": int(seed),
                        "stage": stage,
                    },
                )
            )
    return pd.DataFrame(rows)


def optimize_ensemble_weights(predictions: pd.DataFrame, model_ids: list[str]) -> np.ndarray:
    official = predictions[
        (predictions[MODEL_ID_COL].isin(model_ids))
        & (predictions["dataset"] == "MASTER")
        & (predictions["split_name"] == "official_like_master")
    ]
    grouped = []
    for (_dataset, _split_name, _seed, _stage), group in official.groupby(["dataset", "split_name", "seed", "stage"]):
        pivot = group.pivot_table(index="row_key", columns=MODEL_ID_COL, values="score", aggfunc="first")
        usable = [model_id for model_id in model_ids if model_id in pivot.columns]
        if not usable:
            continue
        y_true = group.groupby("row_key")["label"].first().loc[pivot.index].to_numpy()
        grouped.append((usable, pivot[usable].to_numpy(), y_true))
    if not grouped:
        return np.ones(len(model_ids)) / max(1, len(model_ids))

    def objective(w: np.ndarray) -> float:
        if w.sum() <= 0:
            return 1.0
        y_parts = []
        score_parts = []
        for usable, values, y_true in grouped:
            local_weights = np.asarray([w[model_ids.index(model_id)] for model_id in usable], dtype=float)
            if local_weights.sum() <= 0:
                local_weights = np.ones(len(usable), dtype=float)
            local_weights = local_weights / local_weights.sum()
            score, keep = rowwise_weighted_average(values, local_weights)
            if keep.any():
                y_parts.append(y_true[keep])
                score_parts.append(score[keep])
        if not y_parts:
            return 1.0
        return -average_precision_score(np.concatenate(y_parts), np.concatenate(score_parts))

    initial = np.ones(len(model_ids)) / len(model_ids)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(model_ids),
        constraints=({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},),
        options={"maxiter": 300, "ftol": 1e-8},
    )
    weights = result.x if result.success else initial
    weights = np.maximum(weights, 0.0)
    if weights.sum() <= 0:
        weights[:] = 1.0 / len(weights)
    return weights / weights.sum()


def candidate_lookup(candidates: list[ScoreCandidate]) -> dict[str, ScoreCandidate]:
    return {candidate.name: candidate for candidate in candidates}


def train_export_model(
    candidate: ScoreCandidate,
    seed: int,
    raw_frames: dict[str, pd.DataFrame],
    base_features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    importance_order: list[str],
    output_dir: Path,
    model_name: str,
) -> dict[str, Any]:
    frames, features, cats, schema = build_feature_frames(
        raw_frames,
        base_features,
        categorical_cols,
        indicator_cols,
        candidate.missing_strategy,
        candidate.feature_recipe,
    )
    pool = build_training_pools(frames)[candidate.training_pool]
    train_prepared, _valid, selected, selected_cats, schema_extra = prepare_train_valid(
        candidate,
        pool,
        None,
        features,
        cats,
        importance_order,
        seed,
    )
    model = fit_catboost_weighted(train_prepared, None, selected, selected_cats, candidate.params, seed)
    model_path = output_dir / "models" / f"{model_name}.cbm"
    schema_path = output_dir / "schemas" / f"{model_name}.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    schema.update(schema_extra)
    schema["feature_columns"] = selected
    schema["categorical_columns"] = selected_cats
    schema["candidate"] = candidate.name
    schema["catboost_params"] = candidate.params
    schema["training_pool"] = candidate.training_pool
    schema["training_seed"] = seed
    write_json(schema_path, schema)
    return {
        "candidate": candidate.name,
        "seed": seed,
        "model_path": str(model_path.relative_to(output_dir)),
        "schema_path": str(schema_path.relative_to(output_dir)),
    }


def threshold_policy(results: pd.DataFrame, candidate: str) -> dict[str, Any]:
    def median(dataset: str, split: str, mode: str, fallback: float) -> float:
        subset = results[
            (results["candidate"] == candidate)
            & (results["dataset"] == dataset)
            & (results["split_name"] == split)
            & (results["threshold_mode"] == mode)
        ]
        if subset.empty:
            return fallback
        return float(subset["threshold"].median())

    global_threshold = median("MASTER", "official_like_master", "f1_tuned", 0.5)
    mcc_threshold = median("MASTER", "official_like_master", "mcc_tuned", global_threshold)
    panel_thresholds = {"MASTER": global_threshold}
    for panel in PANEL_NAMES:
        panel_thresholds[panel] = median(panel, "official_like_panels", "f1_tuned", global_threshold)
    return {
        "primary_threshold": 0.5,
        "global_threshold": global_threshold,
        "mcc_threshold": mcc_threshold,
        "panel_thresholds": panel_thresholds,
        "threshold_sources": {
            "global_threshold": "OOF/validation MASTER official_like_master f1_tuned median",
            "mcc_threshold": "OOF/validation MASTER official_like_master mcc_tuned median",
            "panel_thresholds": "same-panel official_like_panels f1_tuned median; panel_no_overlap oracle labels are not used",
        },
    }


def optional_dependency_status() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "package": package,
                "available": str(importlib.util.find_spec(package) is not None),
                "role": "optional diversity/search dependency",
            }
            for package in ("lightgbm", "xgboost", "optuna", "scipy")
        ]
    )


def run_sklearn_baselines(
    frames: dict[str, pd.DataFrame],
    features: list[str],
    cats: list[str],
    seeds: list[int],
) -> pd.DataFrame:
    rows = []
    categorical = [col for col in cats if col in features]
    numeric = [col for col in features if col not in set(categorical)]
    preprocessor = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), categorical), ("num", "passthrough", numeric)],
        sparse_threshold=0.3,
    )
    models = {
        "logistic_zero_flags_scoremax": Pipeline(
            [("prep", preprocessor), ("scale", StandardScaler(with_mean=False)), ("model", LogisticRegression(max_iter=2500, class_weight="balanced", solver="liblinear", random_state=SEED))]
        ),
        "extratrees_zero_flags_scoremax": Pipeline(
            [("prep", preprocessor), ("model", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=-1))]
        ),
    }
    for name, model in models.items():
        for seed in seeds:
            train_df, valid_df = group_stratified_split(frames["MASTER"], seed)
            model.fit(train_df[features], train_df[TARGET_COL])
            score = model.predict_proba(valid_df[features])[:, 1]
            fake = ScoreCandidate(name, name.split("_", 1)[0], {}, "zero_plus_missing_flags", "score_max_stats", "all", "master_only", False, "none")
            rows.extend(evaluation_rows(fake, f"{name}__seed{seed}", "MASTER", "balanced_like_train", len(train_df), valid_df[TARGET_COL], score, seed, "baseline"))
    return pd.DataFrame(rows)


def run() -> None:
    args = parse_args()
    if args.smoke:
        args.screen_configs = min(args.screen_configs, 4)
        args.screen_seeds = min(args.screen_seeds, 2)
        args.final_top_configs = min(args.final_top_configs, 2)
        args.final_seeds = min(args.final_seeds, 2)
        args.ensemble_pool_size = min(args.ensemble_pool_size, 4)

    output_dir = args.output_dir.resolve()
    metrics_dir = output_dir / "metrics"
    predictions_dir = output_dir / "predictions"
    for path in (metrics_dir, predictions_dir, output_dir / "models", output_dir / "schemas"):
        path.mkdir(parents=True, exist_ok=True)

    raw_frames = read_inputs(discover_input_files(args.data_root.resolve()))
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)
    importance_order = load_importance_order(args.data_root / "outputs/metrics/master_feature_importance.csv")
    candidates = candidate_grid(args.screen_configs)
    candidate_map = candidate_lookup(candidates)
    screen_seeds = list(REPEAT_SEEDS[: args.screen_seeds])
    final_seeds = list(REPEAT_SEEDS[: args.final_seeds])

    all_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    frame_cache: dict[tuple[str, str], tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, Any], dict[str, pd.DataFrame]]] = {}

    def get_cached(candidate: ScoreCandidate):
        key = (candidate.missing_strategy, candidate.feature_recipe)
        if key not in frame_cache:
            frames, features, cats, schema = build_feature_frames(
                raw_frames,
                base_features,
                categorical_cols,
                indicator_cols,
                candidate.missing_strategy,
                candidate.feature_recipe,
            )
            frame_cache[key] = (frames, features, cats, schema, build_training_pools(frames))
        return frame_cache[key]

    if args.resume_screen_summary is not None:
        screen_summary = pd.read_csv(args.resume_screen_summary)
        print(f"[resume] screen summary: {args.resume_screen_summary}", flush=True)
    else:
        for idx, candidate in enumerate(candidates, start=1):
            print(f"[screen {idx}/{len(candidates)}] {candidate.name}", flush=True)
            frames, features, cats, _schema, pools = get_cached(candidate)
            for seed in screen_seeds:
                rows, preds = evaluate_catboost_seed(
                    candidate,
                    seed,
                    "screen",
                    frames,
                    pools,
                    features,
                    cats,
                    importance_order,
                    include_panel_internal=False,
                )
                all_rows.extend(rows)
                prediction_rows.extend(preds)
            pd.DataFrame(all_rows).to_csv(metrics_dir / "all_metrics_partial.csv", index=False)

        screen_results = pd.DataFrame(all_rows)
        screen_summary = summarize_results(screen_results)
        screen_summary.to_csv(metrics_dir / "screen_candidate_summary.csv", index=False)
    top_by_official = screen_summary.sort_values("official_like_score", ascending=False).head(args.final_top_configs)["candidate"].tolist()
    top_by_proxy = screen_summary.sort_values("leaderboard_proxy", ascending=False).head(args.final_top_configs)["candidate"].tolist()
    final_names = list(dict.fromkeys(top_by_official + top_by_proxy))[: args.final_top_configs]
    final_candidates = [candidate_map[name] for name in final_names if name in candidate_map]

    for idx, candidate in enumerate(final_candidates, start=1):
        print(f"[final {idx}/{len(final_candidates)}] {candidate.name}", flush=True)
        frames, features, cats, _schema, pools = get_cached(candidate)
        for seed in final_seeds:
            rows, preds = evaluate_catboost_seed(
                candidate,
                seed,
                "final",
                frames,
                pools,
                features,
                cats,
                importance_order,
                include_panel_internal=True,
            )
            all_rows.extend(rows)
            prediction_rows.extend(preds)
        pd.DataFrame(all_rows).to_csv(metrics_dir / "all_metrics_partial.csv", index=False)

    results = pd.DataFrame(all_rows)
    predictions = pd.DataFrame(prediction_rows)
    baseline_frames, baseline_features, baseline_cats, _schema = build_feature_frames(
        raw_frames,
        base_features,
        categorical_cols,
        indicator_cols,
        "zero_plus_missing_flags",
        "score_max_stats",
    )
    baseline_rows = run_sklearn_baselines(baseline_frames, baseline_features, baseline_cats, screen_seeds)
    if not baseline_rows.empty:
        results = pd.concat([results, baseline_rows], ignore_index=True)

    final_model_ids = (
        predictions[predictions["stage"] == "final"]
        .groupby([MODEL_ID_COL, "candidate"])["score"]
        .count()
        .reset_index()
    )
    seed_rank = leaderboard_seed_objectives(results[results["stage"].isin(["screen", "final"])])
    candidate_seed_keys = set(
        f"{row.candidate}__seed{int(row.seed)}__final"
        for row in seed_rank.head(args.ensemble_pool_size).itertuples()
    )
    model_ids = [
        model_id
        for model_id in final_model_ids[MODEL_ID_COL].tolist()
        if model_id in candidate_seed_keys
    ]
    if not model_ids:
        model_ids = final_model_ids[MODEL_ID_COL].head(args.ensemble_pool_size).tolist()
    weights = optimize_ensemble_weights(predictions[predictions["stage"] == "final"], model_ids)
    ensemble_results = ensemble_scores(predictions[predictions["stage"] == "final"], model_ids, weights)
    all_results = pd.concat([results, ensemble_results], ignore_index=True)
    summary = summarize_results(all_results)
    seed_rank = leaderboard_seed_objectives(all_results)

    summary.to_csv(metrics_dir / "candidate_summary.csv", index=False)
    all_results.to_csv(metrics_dir / "all_metrics.csv", index=False)
    seed_rank.to_csv(metrics_dir / "leaderboard_seed_objectives.csv", index=False)
    predictions.to_csv(predictions_dir / "validation_prediction_pool.csv", index=False)
    optional_dependency_status().to_csv(metrics_dir / "optional_dependency_status.csv", index=False)

    best_leaderboard_row = seed_rank.iloc[0].to_dict()
    best_leaderboard_candidate = candidate_map[str(best_leaderboard_row["candidate"])]
    best_official_name = summary[summary["model_type"] == "CatBoost"].sort_values("official_like_score", ascending=False).iloc[0]["candidate"]
    best_official_candidate = candidate_map[str(best_official_name)]

    best_leaderboard_export = train_export_model(
        best_leaderboard_candidate,
        int(best_leaderboard_row["seed"]),
        raw_frames,
        base_features,
        categorical_cols,
        indicator_cols,
        importance_order,
        output_dir,
        "best_leaderboard_proxy",
    )
    best_official_export = train_export_model(
        best_official_candidate,
        SEED,
        raw_frames,
        base_features,
        categorical_cols,
        indicator_cols,
        importance_order,
        output_dir,
        "best_official_like",
    )

    ensemble_members = []
    for idx, (model_id, weight) in enumerate(zip(model_ids, weights)):
        if weight <= 1e-6:
            continue
        parts = model_id.rsplit("__seed", 1)
        candidate_name = parts[0]
        seed = int(parts[1].split("__", 1)[0])
        export = train_export_model(
            candidate_map[candidate_name],
            seed,
            raw_frames,
            base_features,
            categorical_cols,
            indicator_cols,
            importance_order,
            output_dir,
            f"ensemble_model_{idx}_{candidate_name}_seed{seed}",
        )
        export["weight"] = float(weight)
        ensemble_members.append(export)

    policy = threshold_policy(all_results, "best_ensemble")
    write_json(metrics_dir / "threshold_policy.json", policy)
    write_json(metrics_dir / "best_leaderboard_threshold_policy.json", threshold_policy(all_results, best_leaderboard_candidate.name))
    manifest = {
        "base_dir": str(output_dir),
        "selection_summary": {
            "best_leaderboard_proxy": best_leaderboard_export,
            "best_official_like": best_official_export,
            "best_ensemble_model_ids": model_ids,
            "baseline_leaderboard_proxy": BASELINE_LEADERBOARD_PROXY,
            "baseline_official_like_f1": BASELINE_OFFICIAL_LIKE_F1,
            "baseline_official_like_mcc": BASELINE_OFFICIAL_LIKE_MCC,
        },
        "global_ensemble": {
            "mode": "average",
            "members": ensemble_members,
        },
        "panel_ensembles": {},
        "threshold_policy": policy,
    }
    write_json(output_dir / "ensemble_manifest.json", manifest)

    summary_lines = [
        "# Score Maximization Summary",
        "",
        "Rapor dışı agresif skor araması tamamlandı. Panel no-overlap oracle thresholdları final threshold politikasına alınmadı.",
        "",
        "## Best Candidates",
        "",
        markdown_table(
            summary.head(12),
            [
                "candidate",
                "model_type",
                "training_pool",
                "feature_recipe",
                "feature_subset",
                "use_target_encoding",
                "balanced_master_f1",
                "official_like_f1",
                "official_like_mcc",
                "panel_no_overlap_default_mean_f1",
                "worst_panel_f1",
                "leaderboard_proxy",
                "official_like_score",
            ],
        ),
        "",
        "## Best Seed Leaderboard Proxy",
        "",
        markdown_table(seed_rank.head(8), ["candidate", "seed", "balanced_master_f1", "panel_no_overlap_default_mean_f1", "leaderboard_proxy"]),
        "",
        "## Exports",
        "",
        f"- Best leaderboard proxy model: `{best_leaderboard_export['model_path']}`",
        f"- Best official-like model: `{best_official_export['model_path']}`",
        "- Best weighted ensemble manifest: `ensemble_manifest.json`",
        "",
        "## Optional Dependencies",
        "",
        markdown_table(optional_dependency_status(), ["package", "available", "role"]),
        "",
    ]
    (output_dir / "score_max_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"Score max summary: {output_dir / 'score_max_summary.md'}")
    print(f"Best leaderboard proxy: {best_leaderboard_row['candidate']} seed {int(best_leaderboard_row['seed'])} = {best_leaderboard_row['leaderboard_proxy']:.4f}")
    print(f"Best official-like: {best_official_name}")


if __name__ == "__main__":
    run()
