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
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.preprocessing import OneHotEncoder

from perfection_experiments import (
    OFFICIAL_RATIOS,
    best_threshold,
    labels_at_threshold,
    safe_auc,
    write_json,
)
from score_lift_experiments import PANEL_NAMES
from score_maximization_experiments import (
    ID_COL,
    MODEL_ID_COL,
    SAMPLE_WEIGHT_COL,
    TARGET_COL,
    add_oof_target_encoding,
    apply_te_maps,
    benign_heavy_validation,
    exclude_ids,
    group_stratified_split,
    load_importance_order,
    select_features,
)
from teknofest_report_pipeline import (
    SEED,
    discover_input_files,
    feature_columns,
    infer_categorical_columns,
    infer_missing_indicator_columns,
    read_inputs,
)


PANELS = ("MASTER", *PANEL_NAMES)
TARGET_COUNTS = {
    "MASTER": {"pos": 500, "neg": 3000},
    "KANSER": {"pos": 100, "neg": 500},
    "PAH": {"pos": 100, "neg": 250},
    "CFTR": {"pos": 20, "neg": 100},
}
FRIEND_PAIR_FEATURES = ["AA_pair", "CAT_34_pair", "CAT_45_pair", "CAT_35_pair"]
FRIEND_FAMILY_FEATURES = [
    "AL_missing_count",
    "AL_missing_rate",
    "AL_num_mean",
    "AL_num_std",
    "AL_num_min",
    "AL_num_max",
    "AL_num_nonzero_count",
    "EK_missing_count",
    "EK_missing_rate",
    "EK_num_mean",
    "EK_num_std",
    "EK_num_min",
    "EK_num_max",
    "EK_num_nonzero_count",
    "CAT_missing_count",
    "CAT_missing_rate",
    "AA_missing_count",
    "AA_missing_rate",
]
SCORE_NUMERIC_AGG = [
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
    "FE_AL_median",
    "FE_AL_q25",
    "FE_AL_q75",
    "FE_AL_iqr",
    "FE_AL_zero_rate",
    "FE_AL_missing_rate",
    "FE_EK_median",
    "FE_EK_q25",
    "FE_EK_q75",
    "FE_EK_iqr",
    "FE_EK_zero_rate",
    "FE_EK_missing_rate",
    "FE_NUM_median",
    "FE_NUM_q25",
    "FE_NUM_q75",
    "FE_NUM_iqr",
    "FE_NUM_zero_rate",
    "FE_NUM_missing_rate",
    "FE_row_missing_count",
    "FE_row_zero_count",
]
SCORE_CAT_AGG = ["FE_AA_transition_pair", "FE_CAT_pair", "FE_missing_pattern_hash"]
TE_SOURCE_CANDIDATES = [
    "AA_1",
    "AA_2",
    "FE_AA_transition_pair",
    "AA_pair",
    "CAT_1",
    "CAT_2",
    "FE_CAT_pair",
    "CAT_34_pair",
    "CAT_45_pair",
    "CAT_35_pair",
]
BASELINE_PROXY = 0.8672161172161172
BASELINE_OFFICIAL_F1 = 0.5846153846153846
BASELINE_OFFICIAL_MCC = 0.5115521550207629
BASELINE_KANSER_F1 = 0.8
HARD_NEGATIVE_OFFICIAL_F1 = 0.6009389671361502
HARD_NEGATIVE_OFFICIAL_MCC = 0.5364897701532071


@dataclass(frozen=True)
class UnifiedCandidate:
    name: str
    model_type: str
    params: dict[str, Any]
    feature_recipe: str
    training_pool: str
    use_target_encoding: bool
    feature_subset: str = "all"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified score-lab wide experiment using local and friend-repo-inspired ideas."
    )
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/unified_score_lab/experiments/night_run"), type=Path)
    parser.add_argument("--screen-configs", default=18, type=int)
    parser.add_argument("--screen-seeds", default=4, type=int)
    parser.add_argument("--final-top-configs", default=8, type=int)
    parser.add_argument("--final-seeds", default=8, type=int)
    parser.add_argument("--ensemble-pool-size", default=5, type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def target_prevalence(panel: str) -> float:
    counts = TARGET_COUNTS[panel]
    return counts["pos"] / (counts["pos"] + counts["neg"])


def prevalence_weights(labels: pd.Series, panel: str, strength: float = 0.5) -> np.ndarray:
    y = labels.astype(int).to_numpy()
    if len(y) == 0:
        return np.array([], dtype=float)
    current_pos = float(np.mean(y == 1))
    current_neg = 1.0 - current_pos
    target_pos = target_prevalence(panel)
    pos_weight = target_pos / current_pos if current_pos > 0 else 1.0
    neg_weight = (1.0 - target_pos) / current_neg if current_neg > 0 else 1.0
    weights = np.where(y == 1, pos_weight, neg_weight)
    return np.power(weights, strength)


def metric_row(
    candidate: UnifiedCandidate,
    model_id: str,
    dataset: str,
    split_name: str,
    threshold_mode: str,
    threshold: float,
    y_true: pd.Series,
    score: np.ndarray,
    seed: int | str,
    stage: str,
    train_rows: int,
) -> dict[str, Any]:
    pred = labels_at_threshold(score, threshold)
    return {
        "candidate": candidate.name,
        MODEL_ID_COL: model_id,
        "model_type": candidate.model_type,
        "feature_recipe": candidate.feature_recipe,
        "training_pool": candidate.training_pool,
        "feature_subset": candidate.feature_subset,
        "use_target_encoding": candidate.use_target_encoding,
        "dataset": dataset,
        "split_name": split_name,
        "threshold_mode": threshold_mode,
        "threshold": float(threshold),
        "seed": seed,
        "stage": stage,
        "train_rows": int(train_rows),
        "eval_rows": int(len(y_true)),
        "label_0": int((pd.Series(y_true) == 0).sum()),
        "label_1": int((pd.Series(y_true) == 1).sum()),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "pr_auc": safe_auc(average_precision_score, y_true, score),
        "roc_auc": safe_auc(roc_auc_score, y_true, score),
    }


def evaluation_rows(
    candidate: UnifiedCandidate,
    model_id: str,
    dataset: str,
    split_name: str,
    y_true: pd.Series,
    score: np.ndarray,
    seed: int | str,
    stage: str,
    train_rows: int,
) -> list[dict[str, Any]]:
    f1_threshold, _ = best_threshold(y_true, score, "f1")
    mcc_threshold, _ = best_threshold(y_true, score, "mcc")
    return [
        metric_row(candidate, model_id, dataset, split_name, "default_0_5", 0.5, y_true, score, seed, stage, train_rows),
        metric_row(candidate, model_id, dataset, split_name, "f1_tuned", f1_threshold, y_true, score, seed, stage, train_rows),
        metric_row(candidate, model_id, dataset, split_name, "mcc_tuned", mcc_threshold, y_true, score, seed, stage, train_rows),
    ]


def prediction_records(
    candidate: UnifiedCandidate,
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


def safe_numeric_frame(raw: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if not cols:
        return pd.DataFrame(index=raw.index)
    return raw[cols].apply(pd.to_numeric, errors="coerce")


def add_score_stats(
    raw: pd.DataFrame,
    columns: dict[str, Any],
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> None:
    al_cols = [col for col in numeric_cols if col.startswith("AL_") and col in raw.columns]
    ek_cols = [col for col in numeric_cols if col.startswith("EK_") and col in raw.columns]
    present_numeric = [col for col in numeric_cols if col in raw.columns]
    numeric_matrix = safe_numeric_frame(raw, present_numeric)

    def add_stats(prefix: str, cols: list[str]) -> None:
        matrix = safe_numeric_frame(raw, [col for col in cols if col in raw.columns])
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
        columns[f"FE_{prefix}_nonzero_count"] = matrix.fillna(0.0).ne(0.0).sum(axis=1).astype(float)
        columns[f"FE_{prefix}_missing_count"] = matrix.isna().sum(axis=1).astype(float)
        columns[f"FE_{prefix}_missing_rate"] = matrix.isna().mean(axis=1).fillna(0.0).astype(float)

    add_stats("AL", al_cols)
    add_stats("EK", ek_cols)
    add_stats("NUM", present_numeric)
    columns["FE_row_missing_rate"] = numeric_matrix.isna().mean(axis=1).fillna(0.0).astype(float)
    columns["FE_row_zero_rate"] = numeric_matrix.fillna(0.0).eq(0.0).mean(axis=1).fillna(0.0).astype(float)
    columns["FE_row_missing_count"] = numeric_matrix.isna().sum(axis=1).astype(float)
    columns["FE_row_zero_count"] = numeric_matrix.fillna(0.0).eq(0.0).sum(axis=1).astype(float)
    columns["FE_missing_pattern_hash"] = (
        "m"
        + columns["FE_row_missing_count"].astype(int).astype(str)
        + "_z"
        + columns["FE_row_zero_count"].astype(int).astype(str)
    )

    cat_missing = pd.DataFrame(index=raw.index)
    for col in [col for col in categorical_cols if col in raw.columns]:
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


def add_friend_features(raw: pd.DataFrame, columns: dict[str, Any]) -> None:
    if "AA_1" in raw.columns and "AA_2" in raw.columns:
        columns["AA_pair"] = (
            raw["AA_1"].astype("string").fillna("__MISSING__")
            + ">"
            + raw["AA_2"].astype("string").fillna("__MISSING__")
        ).astype(str)
    else:
        columns["AA_pair"] = "__MISSING__>__MISSING__"
    for a, b, new in [
        ("CAT_3", "CAT_4", "CAT_34_pair"),
        ("CAT_4", "CAT_5", "CAT_45_pair"),
        ("CAT_3", "CAT_5", "CAT_35_pair"),
    ]:
        if a in raw.columns and b in raw.columns:
            columns[new] = (
                raw[a].astype("string").fillna("__MISSING__")
                + "|"
                + raw[b].astype("string").fillna("__MISSING__")
            ).astype(str)
        else:
            columns[new] = "__MISSING__|__MISSING__"

    for prefix in ["AL_", "EK_", "CAT_", "AA_"]:
        family_cols = [col for col in raw.columns if col.startswith(prefix)]
        clean = prefix[:-1]
        columns[f"{clean}_missing_count"] = raw[family_cols].isna().sum(axis=1).astype(float) if family_cols else 0.0
        columns[f"{clean}_missing_rate"] = raw[family_cols].isna().mean(axis=1).fillna(0.0).astype(float) if family_cols else 0.0
        numeric_cols = [col for col in family_cols if col.startswith(("AL_", "EK_"))]
        matrix = safe_numeric_frame(raw, numeric_cols)
        if numeric_cols:
            columns[f"{clean}_num_mean"] = matrix.mean(axis=1).fillna(0.0).astype(float)
            columns[f"{clean}_num_std"] = matrix.std(axis=1).fillna(0.0).astype(float)
            columns[f"{clean}_num_min"] = matrix.min(axis=1).fillna(0.0).astype(float)
            columns[f"{clean}_num_max"] = matrix.max(axis=1).fillna(0.0).astype(float)
            columns[f"{clean}_num_nonzero_count"] = matrix.fillna(0.0).ne(0.0).sum(axis=1).astype(float)
        else:
            columns[f"{clean}_num_mean"] = 0.0
            columns[f"{clean}_num_std"] = 0.0
            columns[f"{clean}_num_min"] = 0.0
            columns[f"{clean}_num_max"] = 0.0
            columns[f"{clean}_num_nonzero_count"] = 0.0


def recipe_settings(recipe: str) -> dict[str, bool]:
    return {
        "score_max_stats": {
            "include_panel": False,
            "include_friend": False,
            "include_score_stats": True,
            "drop90": False,
            "missing_flags": True,
        },
        "friend_panel_drop90": {
            "include_panel": True,
            "include_friend": True,
            "include_score_stats": False,
            "drop90": True,
            "missing_flags": False,
        },
        "friend_pairs_plus_ours": {
            "include_panel": False,
            "include_friend": True,
            "include_score_stats": True,
            "drop90": False,
            "missing_flags": True,
        },
        "panel_feature_plus_te": {
            "include_panel": True,
            "include_friend": True,
            "include_score_stats": True,
            "drop90": False,
            "missing_flags": True,
        },
        "drop90_with_missing_flags": {
            "include_panel": True,
            "include_friend": True,
            "include_score_stats": True,
            "drop90": True,
            "missing_flags": True,
        },
    }[recipe]


def build_feature_frames(
    raw_frames: dict[str, pd.DataFrame],
    base_features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    recipe: str,
) -> tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, Any]]:
    settings = recipe_settings(recipe)
    combined = pd.concat([frame[base_features] for frame in raw_frames.values()], ignore_index=True)
    drop90_cols = combined.columns[combined.isna().mean() >= 0.90].tolist() if settings["drop90"] else []
    raw_features = [col for col in base_features if col not in set(drop90_cols)]
    raw_cats = [col for col in categorical_cols if col in raw_features]
    raw_nums = [col for col in raw_features if col not in set(raw_cats)]

    fill_values: dict[str, float] = {}
    for col in raw_nums:
        values = pd.to_numeric(combined[col], errors="coerce")
        if col in indicator_cols:
            fill_values[col] = 1.0
        elif col.startswith("EK_"):
            fill_values[col] = float(values.median()) if not pd.isna(values.median()) else 0.0
        else:
            fill_values[col] = 0.0

    processed: dict[str, pd.DataFrame] = {}
    feature_order: list[str] = []
    cat_order: list[str] = []
    derived_missing_flags: list[str] = []
    for panel_name, raw in raw_frames.items():
        columns: dict[str, Any] = {
            ID_COL: raw[ID_COL].astype(str),
            "__panel": panel_name,
            "__source_priority": 0 if panel_name == "MASTER" else 1,
            TARGET_COL: pd.to_numeric(raw[TARGET_COL], errors="raise").astype(int),
        }
        features: list[str] = []
        cats: list[str] = []
        if settings["include_panel"]:
            columns["Panel"] = panel_name
            features.append("Panel")
            cats.append("Panel")

        for col in raw_features:
            features.append(col)
            if col in raw_cats:
                values = raw[col].astype("string").fillna("NA").replace({"": "NA", "<NA>": "NA"})
                columns[col] = values.astype(str)
                cats.append(col)
            else:
                values = pd.to_numeric(raw[col], errors="coerce")
                columns[col] = values.fillna(fill_values[col]).astype(float)
                missing_col = f"{col}__missing"
                if settings["missing_flags"]:
                    features.append(missing_col)
                    columns[missing_col] = values.isna().astype(float)
                    if panel_name == "MASTER":
                        derived_missing_flags.append(missing_col)

        friend_features: list[str] = []
        if settings["include_friend"]:
            add_friend_features(raw, columns)
            friend_features = FRIEND_PAIR_FEATURES + FRIEND_FAMILY_FEATURES
            features.extend(friend_features)
            cats.extend(FRIEND_PAIR_FEATURES)

        aggregate_numeric: list[str] = []
        aggregate_cats: list[str] = []
        if settings["include_score_stats"]:
            add_score_stats(raw, columns, raw_nums, raw_cats)
            aggregate_numeric = SCORE_NUMERIC_AGG
            aggregate_cats = SCORE_CAT_AGG
            features.extend(aggregate_numeric + aggregate_cats)
            cats.extend(aggregate_cats)

        processed[panel_name] = pd.DataFrame(columns, index=raw.index)
        if not feature_order:
            feature_order = list(dict.fromkeys(features))
            cat_order = [col for col in list(dict.fromkeys(cats)) if col in feature_order]

    schema = {
        "id_column": ID_COL,
        "target_column": TARGET_COL,
        "base_feature_columns": raw_features + (["Panel"] if settings["include_panel"] else []),
        "feature_columns": feature_order,
        "categorical_columns": cat_order,
        "numeric_missing_indicator_columns": [col for col in indicator_cols if col in raw_features],
        "numeric_fill_values": fill_values,
        "derived_missing_flag_columns": list(dict.fromkeys(derived_missing_flags)),
        "missing_strategy": "unified_group_fill_drop90" if settings["drop90"] else "unified_group_fill",
        "feature_recipe": recipe,
        "drop90_columns": drop90_cols,
        "friend_features": friend_features if settings["include_friend"] else [],
        "aggregate_features": {
            "numeric": SCORE_NUMERIC_AGG if settings["include_score_stats"] else [],
            "categorical": SCORE_CAT_AGG if settings["include_score_stats"] else [],
        },
        "include_panel_feature": settings["include_panel"],
    }
    return processed, feature_order, cat_order, schema


def dedup_by_variant(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values(["__source_priority", "__panel"])
        .drop_duplicates(ID_COL, keep="first")
        .reset_index(drop=True)
    )


def add_target_prevalence_weights(df: pd.DataFrame, strength: float = 0.5) -> pd.DataFrame:
    out = df.copy()
    weights = np.ones(len(out), dtype=float)
    for panel in PANELS:
        mask = out["__panel"].astype(str).to_numpy() == panel
        if mask.any():
            weights[mask] = prevalence_weights(out.loc[mask, TARGET_COL], panel, strength=strength)
    out[SAMPLE_WEIGHT_COL] = weights
    return out


def build_training_pools(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    master = frames["MASTER"].copy()
    master[SAMPLE_WEIGHT_COL] = 1.0
    master_ids = set(master[ID_COL].astype(str))
    panel_external = []
    panel_all = []
    for panel in PANEL_NAMES:
        panel_df = frames[panel].copy()
        panel_df[SAMPLE_WEIGHT_COL] = 1.35
        panel_all.append(panel_df)
        panel_external.append(panel_df[~panel_df[ID_COL].astype(str).isin(master_ids)].copy())
    panel_external_df = pd.concat(panel_external, ignore_index=True)
    all_labeled = pd.concat([master, *panel_all], ignore_index=True)
    all_dedup = dedup_by_variant(all_labeled)
    panel_weighted = all_dedup.copy()
    panel_weighted[SAMPLE_WEIGHT_COL] = np.where(panel_weighted["__panel"] == "MASTER", 1.0, 1.75)
    return {
        "master_only": master.reset_index(drop=True),
        "master_plus_panel_no_overlap": dedup_by_variant(pd.concat([master, panel_external_df], ignore_index=True)),
        "all_labeled_dedup": all_dedup,
        "panel_weighted_all_labeled": panel_weighted,
        "target_prevalence_weighted_all": add_target_prevalence_weights(all_dedup),
    }


def validation_sets(frames: dict[str, pd.DataFrame], seed: int) -> dict[tuple[str, str], pd.DataFrame]:
    valid_sets = {
        ("MASTER", "balanced_like_train"): group_stratified_split(frames["MASTER"], seed)[1],
        ("MASTER", "official_like_master"): benign_heavy_validation(
            frames["MASTER"],
            seed,
            OFFICIAL_RATIOS["MASTER"],
            max_neg=500,
        ),
    }
    master_ids = set(frames["MASTER"][ID_COL].astype(str))
    for panel in PANEL_NAMES:
        valid_sets[(panel, "panel_no_overlap")] = frames[panel][
            ~frames[panel][ID_COL].astype(str).isin(master_ids)
        ].copy()
    return valid_sets


def catboost_params(candidate: UnifiedCandidate, seed: int) -> dict[str, Any]:
    params = {
        "loss_function": "Logloss",
        "eval_metric": "F1",
        "random_seed": seed,
        "verbose": False,
        "allow_writing_files": False,
    }
    params.update(candidate.params)
    return params


def prepare_training(
    candidate: UnifiedCandidate,
    train_df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    importance_order: list[str],
    seed: int,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, Any]]:
    schema_extra: dict[str, Any] = {}
    train_prepared = train_df.copy()
    model_features = list(features)
    if candidate.use_target_encoding:
        train_prepared, _valid, te_maps, te_features = add_oof_target_encoding(
            train_df,
            None,
            [col for col in TE_SOURCE_CANDIDATES if col in train_df.columns],
            seed,
        )
        model_features.extend(te_features)
        schema_extra["target_encoding"] = te_maps
    selected = select_features(model_features, candidate.feature_subset, importance_order)
    selected_cats = [col for col in categorical_cols if col in selected]
    return train_prepared, selected, selected_cats, schema_extra


def prepare_eval(
    candidate: UnifiedCandidate,
    valid_df: pd.DataFrame,
    schema_extra: dict[str, Any],
) -> pd.DataFrame:
    if candidate.use_target_encoding:
        return apply_te_maps(valid_df, schema_extra.get("target_encoding", {}))
    return valid_df.copy()


def fit_catboost(
    candidate: UnifiedCandidate,
    train_df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    seed: int,
) -> CatBoostClassifier:
    cat_indices = [features.index(col) for col in categorical_cols if col in features]
    model = CatBoostClassifier(**catboost_params(candidate, seed))
    fit_kwargs: dict[str, Any] = {"cat_features": cat_indices}
    if SAMPLE_WEIGHT_COL in train_df.columns:
        fit_kwargs["sample_weight"] = train_df[SAMPLE_WEIGHT_COL].astype(float).to_numpy()
    model.fit(train_df[features], train_df[TARGET_COL], **fit_kwargs)
    return model


def fit_sklearn(
    candidate: UnifiedCandidate,
    train_df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    seed: int,
) -> Pipeline:
    cat_cols = [col for col in categorical_cols if col in features]
    num_cols = [col for col in features if col not in set(cat_cols)]
    preprocess = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    if candidate.model_type == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=int(candidate.params.get("n_estimators", 500)),
            min_samples_leaf=int(candidate.params.get("min_samples_leaf", 2)),
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    else:
        clf = ExtraTreesClassifier(
            n_estimators=int(candidate.params.get("n_estimators", 600)),
            min_samples_leaf=int(candidate.params.get("min_samples_leaf", 2)),
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
    pipe = Pipeline([("preprocess", preprocess), ("clf", clf)])
    fit_kwargs = {}
    if SAMPLE_WEIGHT_COL in train_df.columns:
        fit_kwargs["clf__sample_weight"] = train_df[SAMPLE_WEIGHT_COL].astype(float).to_numpy()
    pipe.fit(train_df[features], train_df[TARGET_COL], **fit_kwargs)
    return pipe


def evaluate_candidate_seed(
    candidate: UnifiedCandidate,
    seed: int,
    stage: str,
    frames: dict[str, pd.DataFrame],
    pools: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    importance_order: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    valid_sets = validation_sets(frames, seed)
    heldout_ids: set[str] = set()
    for valid_df in valid_sets.values():
        heldout_ids.update(valid_df[ID_COL].astype(str))
    pool = pools[candidate.training_pool]
    train_df = exclude_ids(pool, heldout_ids)
    train_prepared, selected, selected_cats, schema_extra = prepare_training(
        candidate,
        train_df,
        features,
        categorical_cols,
        importance_order,
        seed,
    )
    model_id = f"{candidate.name}__seed{seed}__{stage}"
    if candidate.model_type == "CatBoost":
        model = fit_catboost(candidate, train_prepared, selected, selected_cats, seed)
    else:
        model = fit_sklearn(candidate, train_prepared, selected, selected_cats, seed)

    rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for (dataset, split_name), valid_df in valid_sets.items():
        valid_prepared = prepare_eval(candidate, valid_df, schema_extra)
        if candidate.model_type == "CatBoost":
            score = model.predict_proba(valid_prepared[selected])[:, 1]
        else:
            score = model.predict_proba(valid_prepared[selected])[:, 1]
        rows.extend(
            evaluation_rows(
                candidate,
                model_id,
                dataset,
                split_name,
                valid_prepared[TARGET_COL],
                score,
                seed,
                stage,
                len(train_prepared),
            )
        )
        predictions.extend(
            prediction_records(
                candidate,
                model_id,
                dataset,
                split_name,
                valid_prepared,
                score,
                seed,
                stage,
            )
        )
    return rows, predictions


def candidate_grid(limit: int) -> list[UnifiedCandidate]:
    candidates = [
        UnifiedCandidate(
            "unified_scoremax_te_panelweighted",
            "CatBoost",
            {"iterations": 500, "depth": 5, "learning_rate": 0.015, "l2_leaf_reg": 30.0, "random_strength": 1.5, "bagging_temperature": 1.0, "auto_class_weights": "Balanced"},
            "score_max_stats",
            "panel_weighted_all_labeled",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "friend_panel_drop90_sqrt_depth4",
            "CatBoost",
            {"iterations": 500, "depth": 4, "learning_rate": 0.04, "l2_leaf_reg": 10.0, "auto_class_weights": "SqrtBalanced"},
            "friend_panel_drop90",
            "all_labeled_dedup",
            False,
            "all",
        ),
        UnifiedCandidate(
            "friend_pairs_plus_ours_target_depth5",
            "CatBoost",
            {"iterations": 600, "depth": 5, "learning_rate": 0.035, "l2_leaf_reg": 14.0},
            "friend_pairs_plus_ours",
            "target_prevalence_weighted_all",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "panel_feature_plus_te_target_depth5",
            "CatBoost",
            {"iterations": 600, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 16.0, "random_strength": 1.5},
            "panel_feature_plus_te",
            "target_prevalence_weighted_all",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "drop90_flags_panelweighted_depth5",
            "CatBoost",
            {"iterations": 550, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 12.0, "random_strength": 1.5, "auto_class_weights": "Balanced"},
            "drop90_with_missing_flags",
            "panel_weighted_all_labeled",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "friend_panel_drop90_target_depth5",
            "CatBoost",
            {"iterations": 600, "depth": 5, "learning_rate": 0.035, "l2_leaf_reg": 14.0},
            "friend_panel_drop90",
            "target_prevalence_weighted_all",
            False,
            "all",
        ),
        UnifiedCandidate(
            "unified_random_forest_friend",
            "RandomForest",
            {"n_estimators": 500, "min_samples_leaf": 2},
            "friend_panel_drop90",
            "target_prevalence_weighted_all",
            False,
            "all",
        ),
        UnifiedCandidate(
            "unified_extratrees_friend_pairs",
            "ExtraTrees",
            {"n_estimators": 650, "min_samples_leaf": 2},
            "friend_pairs_plus_ours",
            "target_prevalence_weighted_all",
            False,
            "top300",
        ),
    ]
    rng = np.random.default_rng(SEED)
    recipes = ["score_max_stats", "friend_panel_drop90", "friend_pairs_plus_ours", "panel_feature_plus_te", "drop90_with_missing_flags"]
    pools = ["panel_weighted_all_labeled", "target_prevalence_weighted_all", "all_labeled_dedup", "master_plus_panel_no_overlap"]
    depths = [4, 5, 6]
    lrs = [0.015, 0.025, 0.035, 0.05]
    l2s = [8.0, 12.0, 16.0, 24.0, 30.0]
    while len(candidates) < limit:
        recipe = str(rng.choice(recipes))
        pool = str(rng.choice(pools))
        depth = int(rng.choice(depths))
        use_te = bool(rng.random() < 0.65 and recipe != "friend_panel_drop90")
        params: dict[str, Any] = {
            "iterations": int(rng.choice([450, 550, 700])),
            "depth": depth,
            "learning_rate": float(rng.choice(lrs)),
            "l2_leaf_reg": float(rng.choice(l2s)),
            "random_strength": float(rng.choice([0.5, 1.5, 3.0])),
            "bagging_temperature": float(rng.choice([0.0, 0.5, 1.0])),
        }
        if pool in {"all_labeled_dedup", "master_plus_panel_no_overlap"} and rng.random() < 0.45:
            params["auto_class_weights"] = str(rng.choice(["Balanced", "SqrtBalanced"]))
        candidates.append(
            UnifiedCandidate(
                f"random_unified_{len(candidates)}_{recipe}_{pool}_d{depth}",
                "CatBoost",
                params,
                recipe,
                pool,
                use_te,
                "top300" if rng.random() < 0.7 else "all",
            )
        )
    return candidates[:limit]


def candidate_lookup(candidates: list[UnifiedCandidate]) -> dict[str, UnifiedCandidate]:
    return {candidate.name: candidate for candidate in candidates}


def prefer_final_stage(df: pd.DataFrame, key_columns: list[str]) -> pd.DataFrame:
    if df.empty or "stage" not in df.columns:
        return df
    stage_rank = {"screen": 0, "final": 1, "ensemble": 2}
    out = df.copy()
    out["__stage_rank"] = out["stage"].map(stage_rank).fillna(0).astype(int)
    out = out.sort_values("__stage_rank").drop_duplicates(key_columns, keep="last")
    return out.drop(columns=["__stage_rank"]).reset_index(drop=True)


def top_unique_candidates(summary: pd.DataFrame, sort_columns: list[str], top_n: int) -> list[str]:
    if summary.empty:
        return []
    ascending = [False] * len(sort_columns)
    return (
        summary.sort_values(sort_columns, ascending=ascending)
        .drop_duplicates("candidate", keep="first")
        .head(top_n)["candidate"]
        .astype(str)
        .tolist()
    )


def objective_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (candidate, model_id, seed), group in results.groupby(["candidate", MODEL_ID_COL, "seed"], dropna=False):
        balanced = group[
            (group["dataset"] == "MASTER")
            & (group["split_name"] == "balanced_like_train")
            & (group["threshold_mode"] == "f1_tuned")
        ]
        official = group[
            (group["dataset"] == "MASTER")
            & (group["split_name"] == "official_like_master")
            & (group["threshold_mode"] == "f1_tuned")
        ]
        panels = group[
            (group["dataset"].isin(PANEL_NAMES))
            & (group["split_name"] == "panel_no_overlap")
            & (group["threshold_mode"] == "default_0_5")
        ]
        if balanced.empty or panels.empty:
            continue
        panel_by_name = panels.groupby("dataset")["f1"].mean().to_dict()
        balanced_f1 = float(balanced["f1"].mean())
        panel_mean = float(panels["f1"].mean())
        official_f1 = float(official["f1"].mean()) if not official.empty else np.nan
        official_mcc = float(official["mcc"].mean()) if not official.empty else np.nan
        official_pr = float(official["pr_auc"].mean()) if not official.empty else np.nan
        worst_panel = min(panel_by_name.values()) if panel_by_name else np.nan
        proxy = 0.5 * balanced_f1 + 0.5 * panel_mean
        decision = (
            0.45 * proxy
            + 0.25 * (official_f1 if not pd.isna(official_f1) else 0.0)
            + 0.15 * (official_mcc if not pd.isna(official_mcc) else 0.0)
            + 0.15 * (worst_panel if not pd.isna(worst_panel) else 0.0)
        )
        if panel_by_name.get("KANSER", 0.0) < BASELINE_KANSER_F1:
            decision -= 0.04
        if official_mcc < 0.45:
            decision -= 0.04
        if official_f1 < 0.50:
            decision -= 0.04
        rows.append(
            {
                "candidate": candidate,
                MODEL_ID_COL: model_id,
                "seed": seed,
                "model_type": group["model_type"].iloc[0],
                "feature_recipe": group["feature_recipe"].iloc[0],
                "training_pool": group["training_pool"].iloc[0],
                "feature_subset": group["feature_subset"].iloc[0],
                "use_target_encoding": group["use_target_encoding"].iloc[0],
                "balanced_master_f1": balanced_f1,
                "official_like_f1": official_f1,
                "official_like_mcc": official_mcc,
                "official_like_pr_auc": official_pr,
                "panel_no_overlap_default_mean_f1": panel_mean,
                "kanser_f1": panel_by_name.get("KANSER", np.nan),
                "pah_f1": panel_by_name.get("PAH", np.nan),
                "cftr_f1": panel_by_name.get("CFTR", np.nan),
                "worst_panel_f1": worst_panel,
                "leaderboard_proxy": proxy,
                "balanced_decision_score": decision,
                "eligible_main": bool(
                    panel_by_name.get("KANSER", 0.0) >= BASELINE_KANSER_F1
                    and official_mcc >= 0.45
                    and official_f1 >= 0.50
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["eligible_main", "balanced_decision_score", "leaderboard_proxy"], ascending=False)


def aggregate_candidate_summary(seed_summary: pd.DataFrame) -> pd.DataFrame:
    if seed_summary.empty:
        return pd.DataFrame()
    metric_cols = [
        "balanced_master_f1",
        "official_like_f1",
        "official_like_mcc",
        "official_like_pr_auc",
        "panel_no_overlap_default_mean_f1",
        "kanser_f1",
        "pah_f1",
        "cftr_f1",
        "worst_panel_f1",
        "leaderboard_proxy",
        "balanced_decision_score",
    ]
    return (
        seed_summary.groupby(["candidate", "model_type", "feature_recipe", "training_pool", "feature_subset", "use_target_encoding"], dropna=False)[metric_cols]
        .mean()
        .reset_index()
        .sort_values(["balanced_decision_score", "leaderboard_proxy"], ascending=False)
    )


def ensemble_metrics(
    predictions: pd.DataFrame,
    candidate_names: list[str],
    candidate_name: str,
    mode: str,
) -> list[dict[str, Any]]:
    subset = predictions[predictions["candidate"].isin(candidate_names)].copy()
    if subset.empty:
        return []
    if mode == "rank_average":
        subset["ensemble_score"] = subset.groupby(["candidate", "dataset", "split_name", "seed"])["score"].rank(method="average", pct=True)
    else:
        subset["ensemble_score"] = subset["score"]
    rows = []
    fake = UnifiedCandidate(candidate_name, "UnifiedEnsemble", {}, mode, "mixed", False)
    grouped = (
        subset.groupby(["row_key", "dataset", "split_name", "seed", ID_COL, "label"], dropna=False)
        .agg(score=("ensemble_score", "mean"), count=("ensemble_score", "count"))
        .reset_index()
    )
    grouped = grouped[grouped["count"] >= min(2, len(candidate_names))]
    for (dataset, split_name), group in grouped.groupby(["dataset", "split_name"]):
        rows.extend(
            evaluation_rows(
                fake,
                f"{candidate_name}__aggregate",
                dataset,
                split_name,
                group["label"].astype(int),
                group["score"].to_numpy(float),
                "aggregate",
                "ensemble",
                int(group["count"].sum()),
            )
        )
    return rows


def top_rate_diagnostic(predictions: pd.DataFrame, candidate: str) -> pd.DataFrame:
    subset = predictions[
        (predictions["candidate"] == candidate)
        & (predictions["split_name"] == "panel_no_overlap")
        & (predictions["dataset"].isin(PANEL_NAMES))
    ].copy()
    rows = []
    for panel, group in subset.groupby("dataset"):
        y = group["label"].astype(int).to_numpy()
        if len(y) == 0:
            continue
        best = None
        for multiplier in np.arange(0.5, 5.01, 0.25):
            rate = min(1.0, target_prevalence(panel) * multiplier)
            k = int(round(len(group) * rate))
            pred = np.zeros(len(group), dtype=int)
            if k > 0:
                top_idx = np.argsort(-group["score"].to_numpy())[:k]
                pred[top_idx] = 1
            row = {
                "candidate": candidate,
                "panel": panel,
                "multiplier": float(multiplier),
                "predicted_positive_rate": float(rate),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "mcc": float(matthews_corrcoef(y, pred)),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
            }
            if best is None or (row["f1"], row["mcc"]) > (best["f1"], best["mcc"]):
                best = row
        if best:
            rows.append(best)
    return pd.DataFrame(rows)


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
        panel_thresholds[panel] = median(panel, "panel_no_overlap", "f1_tuned", global_threshold)
    return {
        "primary_threshold": 0.5,
        "global_threshold": global_threshold,
        "mcc_threshold": mcc_threshold,
        "panel_thresholds": panel_thresholds,
        "threshold_sources": {
            "global_threshold": "MASTER official_like_master f1_tuned median from validation",
            "mcc_threshold": "MASTER official_like_master mcc_tuned median from validation",
            "panel_thresholds": "panel_no_overlap diagnostic; use carefully for reporting, not as oracle final unless panel validation approved",
        },
    }


def export_catboost_model(
    candidate: UnifiedCandidate,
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
        candidate.feature_recipe,
    )
    pool = build_training_pools(frames)[candidate.training_pool]
    train_prepared, selected, selected_cats, schema_extra = prepare_training(
        candidate,
        pool,
        features,
        cats,
        importance_order,
        seed,
    )
    model = fit_catboost(candidate, train_prepared, selected, selected_cats, seed)
    model_path = output_dir / "models" / f"{model_name}.cbm"
    schema_path = output_dir / "schemas" / f"{model_name}.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    schema.update(schema_extra)
    schema["feature_columns"] = selected
    schema["categorical_columns"] = selected_cats
    schema["candidate"] = candidate.name
    schema["model_type"] = candidate.model_type
    schema["catboost_params"] = candidate.params
    schema["training_pool"] = candidate.training_pool
    schema["training_seed"] = seed
    write_json(schema_path, schema)
    return {
        "candidate": candidate.name,
        "seed": int(seed),
        "model_path": str(model_path.relative_to(output_dir)),
        "schema_path": str(schema_path.relative_to(output_dir)),
    }


def optional_dependency_status() -> pd.DataFrame:
    packages = ["lightgbm", "xgboost", "optuna"]
    return pd.DataFrame(
        [
            {
                "package": package,
                "available": importlib.util.find_spec(package) is not None,
                "used_in_this_run": False,
            }
            for package in packages
        ]
    )


def write_summary(output_dir: Path, seed_summary: pd.DataFrame, candidate_summary: pd.DataFrame, diagnostic: pd.DataFrame, exports: dict[str, Any]) -> None:
    best = seed_summary.iloc[0] if not seed_summary.empty else pd.Series(dtype=object)
    lines = [
        "# Unified Score Boost Summary",
        "",
        "Arkadaş repo fikirleri bizim leakage-safe pipeline içinde yeniden denendi.",
        "",
        "## Best Balanced Candidate",
        "",
    ]
    if not best.empty:
        lines.extend(
            [
                f"- Candidate: `{best['candidate']}` seed `{best['seed']}`.",
                f"- Balanced decision score: `{best['balanced_decision_score']:.4f}`.",
                f"- Leaderboard proxy: `{best['leaderboard_proxy']:.4f}`.",
                f"- Official-like F1/MCC: `{best['official_like_f1']:.4f}` / `{best['official_like_mcc']:.4f}`.",
                f"- Panel mean/KANSER F1: `{best['panel_no_overlap_default_mean_f1']:.4f}` / `{best['kanser_f1']:.4f}`.",
            ]
        )
    lines.extend(
        [
            "",
            "## Exported Artifacts",
            "",
            f"- Best single: `{exports.get('best_single', {}).get('model_path', 'n/a')}`.",
            f"- Ensemble manifest: `{exports.get('ensemble_manifest', 'n/a')}`.",
            "",
            "## Baseline Guardrails",
            "",
            f"- Previous proxy: `{BASELINE_PROXY:.4f}`.",
            f"- Previous official-like F1/MCC: `{BASELINE_OFFICIAL_F1:.4f}` / `{BASELINE_OFFICIAL_MCC:.4f}`.",
            f"- Previous KANSER F1: `{BASELINE_KANSER_F1:.4f}`.",
            f"- Hard-negative official-like F1/MCC: `{HARD_NEGATIVE_OFFICIAL_F1:.4f}` / `{HARD_NEGATIVE_OFFICIAL_MCC:.4f}`.",
            "",
            "## Diagnostic Top-Rate Policy",
            "",
        ]
    )
    if diagnostic.empty:
        lines.append("Top-rate diagnostic üretilemedi.")
    else:
        lines.extend(["| panel | multiplier | rate | f1 | mcc |", "| --- | ---: | ---: | ---: | ---: |"])
        for row in diagnostic.to_dict("records"):
            lines.append(
                f"| {row['panel']} | {row['multiplier']:.2f} | {row['predicted_positive_rate']:.4f} | {row['f1']:.4f} | {row['mcc']:.4f} |"
            )
    output_dir.joinpath("unified_score_boost_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.screen_configs = min(args.screen_configs, 4)
        args.screen_seeds = min(args.screen_seeds, 2)
        args.final_top_configs = min(args.final_top_configs, 2)
        args.final_seeds = min(args.final_seeds, 2)
        args.ensemble_pool_size = min(args.ensemble_pool_size, 2)

    output_dir = args.output_dir.resolve()
    metrics_dir = output_dir / "metrics"
    predictions_dir = output_dir / "predictions"
    for path in [metrics_dir, predictions_dir, output_dir / "models", output_dir / "schemas"]:
        path.mkdir(parents=True, exist_ok=True)

    raw_frames = read_inputs(discover_input_files(args.data_root.resolve()))
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)
    importance_order = load_importance_order(args.data_root / "outputs/metrics/master_feature_importance.csv")
    candidates = candidate_grid(args.screen_configs)
    candidate_map = candidate_lookup(candidates)
    screen_seeds = [7, 19, 42, 2026, 73, 123, 404, 777][: args.screen_seeds]
    final_seeds = [7, 19, 42, 2026, 73, 123, 404, 777][: args.final_seeds]

    frame_cache: dict[str, tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, Any], dict[str, pd.DataFrame]]] = {}

    def get_cached(candidate: UnifiedCandidate):
        if candidate.feature_recipe not in frame_cache:
            frames, features, cats, schema = build_feature_frames(
                raw_frames,
                base_features,
                categorical_cols,
                indicator_cols,
                candidate.feature_recipe,
            )
            frame_cache[candidate.feature_recipe] = (frames, features, cats, schema, build_training_pools(frames))
        return frame_cache[candidate.feature_recipe]

    rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for idx, candidate in enumerate(candidates, start=1):
        print(f"[screen {idx}/{len(candidates)}] {candidate.name}", flush=True)
        frames, features, cats, _schema, pools = get_cached(candidate)
        for seed in screen_seeds:
            r, p = evaluate_candidate_seed(candidate, seed, "screen", frames, pools, features, cats, importance_order)
            rows.extend(r)
            prediction_rows.extend(p)
        pd.DataFrame(rows).to_csv(metrics_dir / "all_metrics_partial.csv", index=False)

    screen_results = pd.DataFrame(rows)
    screen_seed_summary = objective_summary(screen_results)
    screen_seed_summary.to_csv(metrics_dir / "screen_seed_summary.csv", index=False)
    top_by_decision = top_unique_candidates(screen_seed_summary, ["eligible_main", "balanced_decision_score", "leaderboard_proxy"], args.final_top_configs)
    top_by_proxy = top_unique_candidates(screen_seed_summary, ["leaderboard_proxy", "balanced_decision_score"], args.final_top_configs)
    top_by_official = top_unique_candidates(screen_seed_summary, ["official_like_f1", "official_like_mcc"], args.final_top_configs)
    final_names = list(dict.fromkeys(top_by_decision + top_by_proxy + top_by_official))[: args.final_top_configs]
    final_candidates = [candidate_map[name] for name in final_names if name in candidate_map]

    for idx, candidate in enumerate(final_candidates, start=1):
        print(f"[final {idx}/{len(final_candidates)}] {candidate.name}", flush=True)
        frames, features, cats, _schema, pools = get_cached(candidate)
        for seed in final_seeds:
            r, p = evaluate_candidate_seed(candidate, seed, "final", frames, pools, features, cats, importance_order)
            rows.extend(r)
            prediction_rows.extend(p)
        pd.DataFrame(rows).to_csv(metrics_dir / "all_metrics_partial.csv", index=False)

    results = pd.DataFrame(rows)
    predictions = pd.DataFrame(prediction_rows)
    final_results = prefer_final_stage(
        results[results["stage"].isin(["screen", "final"])],
        ["candidate", "seed", "dataset", "split_name", "threshold_mode"],
    )
    predictions = prefer_final_stage(
        predictions,
        ["candidate", "seed", "row_key"],
    )
    seed_summary = objective_summary(final_results)
    candidate_summary = aggregate_candidate_summary(seed_summary)

    top_catboost_names = (
        seed_summary[seed_summary["model_type"] == "CatBoost"]
        .head(args.ensemble_pool_size)["candidate"]
        .drop_duplicates()
        .tolist()
    )
    ensemble_rows = []
    if top_catboost_names:
        ensemble_rows.extend(ensemble_metrics(predictions, top_catboost_names, "unified_probability_ensemble", "probability_average"))
        ensemble_rows.extend(ensemble_metrics(predictions, top_catboost_names, "unified_rank_average_ensemble", "rank_average"))
    analysis_results = final_results.copy()
    if ensemble_rows:
        ensemble_results = pd.DataFrame(ensemble_rows)
        analysis_results = pd.concat([analysis_results, ensemble_results], ignore_index=True)
        seed_summary = objective_summary(analysis_results)
        candidate_summary = aggregate_candidate_summary(seed_summary)

    best_candidate_name = str(seed_summary[seed_summary["model_type"] == "CatBoost"].iloc[0]["candidate"])
    diagnostic = top_rate_diagnostic(predictions, best_candidate_name)

    exports: dict[str, Any] = {}
    best_single_row = seed_summary[seed_summary["model_type"] == "CatBoost"].iloc[0]
    best_single_candidate = candidate_map[str(best_single_row["candidate"])]
    best_single_export = export_catboost_model(
        best_single_candidate,
        int(best_single_row["seed"]),
        raw_frames,
        base_features,
        categorical_cols,
        indicator_cols,
        importance_order,
        output_dir,
        "best_unified_single",
    )
    exports["best_single"] = best_single_export
    write_json(metrics_dir / "best_unified_single_threshold_policy.json", threshold_policy(analysis_results, best_single_candidate.name))

    ensemble_members = []
    for idx, row in enumerate(seed_summary[seed_summary["model_type"] == "CatBoost"].head(args.ensemble_pool_size).itertuples()):
        candidate = candidate_map[str(row.candidate)]
        export = export_catboost_model(
            candidate,
            int(row.seed),
            raw_frames,
            base_features,
            categorical_cols,
            indicator_cols,
            importance_order,
            output_dir,
            f"ensemble_model_{idx}_{candidate.name}_seed{int(row.seed)}",
        )
        export["weight"] = 1.0
        ensemble_members.append(export)
    manifest = {
        "base_dir": str(output_dir),
        "selection_summary": {
            "best_single": best_single_export,
            "member_count": len(ensemble_members),
            "policy": "top balanced_decision_score CatBoost models; friend repo models excluded due missing license",
        },
        "global_ensemble": {
            "mode": "average",
            "members": ensemble_members,
        },
        "panel_ensembles": {},
        "threshold_policy": threshold_policy(analysis_results, "unified_probability_ensemble") if ensemble_rows else threshold_policy(analysis_results, best_single_candidate.name),
    }
    write_json(output_dir / "ensemble_manifest.json", manifest)
    exports["ensemble_manifest"] = "ensemble_manifest.json"

    analysis_results.to_csv(metrics_dir / "all_metrics.csv", index=False)
    predictions.to_csv(predictions_dir / "validation_prediction_pool.csv", index=False)
    seed_summary.to_csv(metrics_dir / "seed_objectives.csv", index=False)
    candidate_summary.to_csv(metrics_dir / "candidate_summary.csv", index=False)
    diagnostic.to_csv(metrics_dir / "top_rate_diagnostic.csv", index=False)
    optional_dependency_status().to_csv(metrics_dir / "optional_dependency_status.csv", index=False)
    write_json(metrics_dir / "selection_manifest.json", exports)
    write_summary(output_dir, seed_summary, candidate_summary, diagnostic, exports)
    print(f"Unified score boost written to {output_dir}")
    print(f"Best balanced: {best_single_row['candidate']} seed {int(best_single_row['seed'])} decision={best_single_row['balanced_decision_score']:.4f}")


if __name__ == "__main__":
    main()
