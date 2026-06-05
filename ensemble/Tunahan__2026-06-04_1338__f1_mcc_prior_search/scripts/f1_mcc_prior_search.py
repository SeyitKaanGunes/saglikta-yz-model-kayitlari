#!/usr/bin/env python3
"""Official-prior F1/MCC model + preprocessing search.

The key rule of this run is: train distribution is not the selector. Models,
preprocessing choices, calibration, and thresholds are selected on validation
splits that mimic the official benign-heavy panel priors.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hidden_test_strategy_experiments import (
    hidden_candidate_grid,
    read_hard_negative_ids,
    weighted_pool,
)
from integrated_tactical_night_run import (
    add_density_ratio_clip_pool,
    apply_native_nan_strategy,
    resolve_drop_features,
)
from master_pah_specialist_experiments import build_specialist_pools, specialist_candidates
from perfection_experiments import THRESHOLD_GRID, labels_at_threshold, safe_auc, write_json
from score_lift_experiments import PANEL_NAMES
from score_maximization_experiments import (
    ID_COL,
    MODEL_ID_COL,
    SAMPLE_WEIGHT_COL,
    TARGET_COL,
    load_importance_order,
)
from tactical_score_sprint import top_shift_features
from teknofest_report_pipeline import (
    discover_input_files,
    feature_columns,
    infer_categorical_columns,
    infer_missing_indicator_columns,
    read_inputs,
)
from unified_score_boost_experiments import (
    TE_SOURCE_CANDIDATES,
    UnifiedCandidate,
    build_feature_frames,
    candidate_lookup,
    fit_catboost,
    fit_sklearn,
    prepare_eval,
    prepare_training,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "f1_mcc_prior_search"
PANELS = ("MASTER", *PANEL_NAMES)
OFFICIAL_COUNTS = {
    "MASTER": {"pos": 500, "neg": 3000},
    "KANSER": {"pos": 100, "neg": 500},
    "PAH": {"pos": 100, "neg": 250},
    "CFTR": {"pos": 20, "neg": 100},
}
SCARCE_FIRST = ("CFTR", "PAH", "KANSER", "MASTER")
BASELINE_MACRO_F1 = 0.8275301635499004
BASELINE_MACRO_MCC = 0.7300376261074363
BASELINE_MASTER_MCC = 0.5870908553082017
BASELINE_PAH_MCC = 0.6473856718448013
BASELINE_ROUTER_MANIFEST = (
    ROOT
    / "outputs"
    / "panel_router_score_optimizer_with_exports"
    / "manifests"
    / "predict_teknofest_panel_router_manifest.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Official-prior F1/MCC search.")
    parser.add_argument("--data-root", default=ROOT, type=Path)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--screen-configs", default=18, type=int)
    parser.add_argument("--seeds", default="7,42,202,404")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--adversarial-audit",
        default=ROOT / "outputs" / "integrated_tactical_night_run" / "night_run" / "metrics" / "adversarial_shift_audit.csv",
        type=Path,
    )
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "metrics": output_dir / "metrics",
        "models": output_dir / "models",
        "schemas": output_dir / "schemas",
        "manifests": output_dir / "manifests",
        "predictions": output_dir / "predictions",
        "reports": output_dir / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def official_ratio(panel: str) -> float:
    counts = OFFICIAL_COUNTS[panel]
    return counts["neg"] / counts["pos"]


def safe_int_seed_list(raw: str, smoke: bool) -> list[int]:
    seeds = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return seeds[:2] if smoke else seeds


def metrics_from_scores(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    pred = labels_at_threshold(score, threshold)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "threshold": float(threshold),
        "rows": int(len(y)),
        "label_0": int((y == 0).sum()),
        "label_1": int((y == 1).sum()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float((pred == y).mean()) if len(y) else 0.0,
        "balanced_accuracy": float((recall_score(y, pred, zero_division=0) + specificity) / 2.0),
        "pr_auc": safe_auc(average_precision_score, pd.Series(y), score),
        "roc_auc": safe_auc(roc_auc_score, pd.Series(y), score),
        "predicted_positive_rate": float(pred.mean()) if len(pred) else 0.0,
    }


def panel_f1_mcc(f1: float, mcc: float) -> float:
    return 0.55 * float(f1) + 0.45 * float(mcc)


def threshold_grid(y_true: np.ndarray, score: np.ndarray, panel: str) -> pd.DataFrame:
    rows = []
    target_rate = OFFICIAL_COUNTS[panel]["pos"] / (OFFICIAL_COUNTS[panel]["pos"] + OFFICIAL_COUNTS[panel]["neg"])
    for threshold in THRESHOLD_GRID:
        row = metrics_from_scores(y_true, score, float(threshold))
        row["panel"] = panel
        row["threshold_objective"] = panel_f1_mcc(row["f1"], row["mcc"])
        row["target_positive_rate"] = target_rate
        row["positive_rate_distance"] = abs(row["predicted_positive_rate"] - target_rate)
        rows.append(row)
    return pd.DataFrame(rows)


def select_threshold(grid: pd.DataFrame, mode: str, panel: str) -> pd.Series:
    if grid.empty:
        return pd.Series(metrics_from_scores(np.array([0, 1]), np.array([0.0, 1.0]), 0.5))
    if mode == "f1_mcc":
        return grid.sort_values(["threshold_objective", "f1", "mcc", "precision"], ascending=False).iloc[0]
    if mode == "f1_only":
        return grid.sort_values(["f1", "mcc", "precision"], ascending=False).iloc[0]
    if mode == "mcc_only":
        return grid.sort_values(["mcc", "f1", "precision"], ascending=False).iloc[0]
    if mode == "precision_floor":
        floor = 0.58 if panel == "MASTER" else 0.70
        eligible = grid[grid["precision"] >= floor]
        if eligible.empty:
            eligible = grid
        return eligible.sort_values(["f1", "mcc", "precision"], ascending=False).iloc[0]
    if mode == "positive_rate_controlled":
        return grid.sort_values(["positive_rate_distance", "threshold_objective"], ascending=[True, False]).iloc[0]
    raise ValueError(f"Unknown threshold mode: {mode}")


def group_label_index(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df[[ID_COL, TARGET_COL]]
        .dropna(subset=[ID_COL, TARGET_COL])
        .assign(**{ID_COL: lambda x: x[ID_COL].astype(str), TARGET_COL: lambda x: pd.to_numeric(x[TARGET_COL]).astype(int)})
        .drop_duplicates(ID_COL, keep="first")
        .reset_index(drop=True)
    )
    return grouped


def choose_prior_ids(
    df: pd.DataFrame,
    panel: str,
    seed: int,
    assigned_ids: set[str],
) -> tuple[set[str], set[str], dict[str, Any]]:
    rng = np.random.default_rng(seed + sum(ord(c) for c in panel) * 17)
    groups = group_label_index(df)
    groups = groups[~groups[ID_COL].astype(str).isin(assigned_ids)].copy()
    pos = groups.loc[groups[TARGET_COL] == 1, ID_COL].astype(str).to_numpy()
    neg = groups.loc[groups[TARGET_COL] == 0, ID_COL].astype(str).to_numpy()
    rng.shuffle(pos)
    rng.shuffle(neg)
    ratio = official_ratio(panel)
    neg_per_split = max(1, len(neg) // 3)
    pos_per_split = max(1, int(np.ceil(neg_per_split / ratio)))
    pos_per_split = min(pos_per_split, max(1, len(pos) // 3))
    neg_per_split = min(neg_per_split, max(1, len(neg) // 2))
    if len(pos) < pos_per_split * 2:
        pos_per_split = max(1, len(pos) // 2)
    if len(neg) < neg_per_split * 2:
        neg_per_split = max(1, len(neg) // 2)

    tune_ids = set(pos[:pos_per_split]) | set(neg[:neg_per_split])
    lock_start_pos = pos_per_split
    lock_start_neg = neg_per_split
    lock_ids = set(pos[lock_start_pos : lock_start_pos + pos_per_split]) | set(
        neg[lock_start_neg : lock_start_neg + neg_per_split]
    )
    audit = {
        "panel": panel,
        "available_pos": int(len(pos)),
        "available_neg": int(len(neg)),
        "target_neg_pos_ratio": ratio,
        "tune_pos": int(pos_per_split),
        "tune_neg": int(neg_per_split),
        "lockbox_pos": int(pos_per_split),
        "lockbox_neg": int(neg_per_split),
        "tune_ratio_neg_pos": float(neg_per_split / max(pos_per_split, 1)),
        "lockbox_ratio_neg_pos": float(neg_per_split / max(pos_per_split, 1)),
    }
    return tune_ids, lock_ids, audit


def make_prior_splits(frames: dict[str, pd.DataFrame], seed: int) -> tuple[dict[tuple[str, str], pd.DataFrame], set[str], pd.DataFrame]:
    assigned: set[str] = set()
    heldout: set[str] = set()
    split_frames: dict[tuple[str, str], pd.DataFrame] = {}
    audits = []
    for panel in SCARCE_FIRST:
        tune_ids, lock_ids, audit = choose_prior_ids(frames[panel], panel, seed, assigned)
        assigned.update(tune_ids)
        assigned.update(lock_ids)
        heldout.update(tune_ids)
        heldout.update(lock_ids)
        audits.append(audit)
        panel_df = frames[panel].copy()
        ids = panel_df[ID_COL].astype(str)
        split_frames[(panel, "threshold_tune")] = panel_df[ids.isin(tune_ids)].copy().reset_index(drop=True)
        split_frames[(panel, "lockbox_eval")] = panel_df[ids.isin(lock_ids)].copy().reset_index(drop=True)
    return split_frames, heldout, pd.DataFrame(audits)


def load_shift_features(path: Path) -> list[str]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    return top_shift_features(pd.read_csv(path), 50)


def f1_cache_builder(
    raw_frames: dict[str, pd.DataFrame],
    base_features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    hard_negative_ids: set[str],
    smoke: bool,
):
    cache: dict[str, tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, pd.DataFrame], dict[str, Any]]] = {}

    def get(recipe: str):
        if recipe not in cache:
            native = recipe.endswith("__native_nan")
            base_recipe = recipe.replace("__native_nan", "")
            frames, features, cats, schema = build_feature_frames(
                raw_frames,
                base_features,
                categorical_cols,
                indicator_cols,
                base_recipe,
            )
            if native:
                frames, schema = apply_native_nan_strategy(raw_frames, frames, features, cats, schema)
            pools = build_specialist_pools(frames, hard_negative_ids)
            pools = add_density_ratio_clip_pool(frames, features, cats, pools, smoke)
            base_pool = pools["all_labeled_dedup"]
            panel_pool = pools["panel_weighted_all_labeled"]
            for weight in [1.5, 2.0, 3.0, 4.0]:
                key = str(weight).replace(".", "_")
                pools[f"neg_weight_{key}_all"] = weighted_pool(base_pool, label_weights={0: weight, 1: 1.0})
                pools[f"neg_weight_{key}_panel"] = weighted_pool(panel_pool, label_weights={0: weight, 1: 1.0})
            schema["feature_recipe"] = recipe
            cache[recipe] = (frames, features, cats, pools, schema)
        return cache[recipe]

    return get


def f1_mcc_candidates(screen_configs: int, smoke: bool) -> tuple[list[UnifiedCandidate], dict[str, list[str]]]:
    hidden_map = candidate_lookup(hidden_candidate_grid(max(70, screen_configs)))
    specialist_map = candidate_lookup(specialist_candidates(False))
    candidates: list[UnifiedCandidate] = []
    drop_map: dict[str, list[str]] = {}

    master_base = hidden_map["hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5"]
    master_adv = replace(master_base, name=f"{master_base.name}_advprune_top10")
    candidates.extend(
        [
            master_adv,
            hidden_map["hidden_random_31_panel_feature_plus_te_official_hardened_all_labeled_d4"],
            specialist_map["mcc_pah_recall_safe_friend_d5"],
            replace(hidden_map["hidden_anchor_scoremax_balanced_d5"], name="hidden_anchor_scoremax_balanced_d5_precision_guarded", training_pool="official_hardened_all_labeled"),
        ]
    )
    drop_map[master_adv.name] = ["__TOP10_SHIFT__"]

    for weight_key, weight_label in [("1_5", "15"), ("2_0", "20"), ("3_0", "30"), ("4_0", "40")]:
        candidates.append(
            UnifiedCandidate(
                f"f1mcc_scoremax_negw{weight_label}_d4",
                "CatBoost",
                {"iterations": 650, "depth": 4, "learning_rate": 0.022, "l2_leaf_reg": 32.0, "random_strength": 2.0, "bagging_temperature": 1.0},
                "score_max_stats",
                f"neg_weight_{weight_key}_all",
                True,
                "top300",
            )
        )
        candidates.append(
            UnifiedCandidate(
                f"f1mcc_panelte_negw{weight_label}_d4",
                "CatBoost",
                {"iterations": 650, "depth": 4, "learning_rate": 0.025, "l2_leaf_reg": 28.0, "random_strength": 2.0, "bagging_temperature": 0.5},
                "panel_feature_plus_te",
                f"neg_weight_{weight_key}_panel",
                True,
                "top300",
            )
        )
    candidates.extend(
        [
            UnifiedCandidate(
                "f1mcc_native_nan_scoremax_negw20_d5",
                "CatBoost",
                {"iterations": 700, "depth": 5, "learning_rate": 0.018, "l2_leaf_reg": 40.0, "random_strength": 2.0, "bagging_temperature": 1.0},
                "score_max_stats__native_nan",
                "neg_weight_2_0_panel",
                True,
                "top300",
            ),
            UnifiedCandidate(
                "f1mcc_logreg_scoremax_negw20",
                "LogisticRegression",
                {"C": 0.35, "class_weight": None, "max_iter": 1400},
                "score_max_stats",
                "neg_weight_2_0_all",
                False,
                "top300",
            ),
            UnifiedCandidate(
                "f1mcc_logreg_friend_negw30",
                "LogisticRegression",
                {"C": 0.25, "class_weight": None, "max_iter": 1400},
                "friend_pairs_plus_ours",
                "neg_weight_3_0_all",
                False,
                "top300",
            ),
            UnifiedCandidate(
                "f1mcc_extratrees_friend_negw20",
                "ExtraTrees",
                {"n_estimators": 180 if smoke else 650, "min_samples_leaf": 2},
                "friend_pairs_plus_ours",
                "neg_weight_2_0_all",
                False,
                "top300",
            ),
            UnifiedCandidate(
                "f1mcc_randomforest_scoremax_negw30",
                "RandomForest",
                {"n_estimators": 140 if smoke else 550, "min_samples_leaf": 3},
                "score_max_stats",
                "neg_weight_3_0_panel",
                False,
                "top300",
            ),
        ]
    )
    if smoke:
        keep = [
            master_adv.name,
            "f1mcc_scoremax_negw20_d4",
            "f1mcc_logreg_scoremax_negw20",
            "f1mcc_extratrees_friend_negw20",
        ]
        by_name = {c.name: c for c in candidates}
        return [by_name[name] for name in keep], {k: v for k, v in drop_map.items() if k in keep}
    return candidates[:screen_configs], drop_map


def fit_logistic(candidate: UnifiedCandidate, train_df: pd.DataFrame, features: list[str], cats: list[str], seed: int) -> Pipeline:
    cat_cols = [col for col in cats if col in features]
    num_cols = [col for col in features if col not in set(cat_cols)]
    preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    clf = LogisticRegression(
        C=float(candidate.params.get("C", 1.0)),
        class_weight=candidate.params.get("class_weight"),
        max_iter=int(candidate.params.get("max_iter", 1000)),
        n_jobs=-1,
        random_state=seed,
    )
    pipe = Pipeline([("preprocess", preprocess), ("clf", clf)])
    fit_kwargs = {}
    if SAMPLE_WEIGHT_COL in train_df.columns:
        fit_kwargs["clf__sample_weight"] = train_df[SAMPLE_WEIGHT_COL].astype(float).to_numpy()
    pipe.fit(train_df[features], train_df[TARGET_COL], **fit_kwargs)
    return pipe


def fit_model(candidate: UnifiedCandidate, train_df: pd.DataFrame, features: list[str], cats: list[str], seed: int):
    if candidate.model_type == "CatBoost":
        return fit_catboost(candidate, train_df, features, cats, seed)
    if candidate.model_type in {"ExtraTrees", "RandomForest"}:
        return fit_sklearn(candidate, train_df, features, cats, seed)
    if candidate.model_type == "LogisticRegression":
        return fit_logistic(candidate, train_df, features, cats, seed)
    raise ValueError(f"Unsupported model type: {candidate.model_type}")


def predict_model(model: Any, candidate: UnifiedCandidate, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    if candidate.model_type == "CatBoost":
        return model.predict_proba(df[features])[:, 1]
    return model.predict_proba(df[features])[:, 1]


def calibrate_scores(method: str, y_tune: np.ndarray, tune_score: np.ndarray, lock_score: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, bool]:
    y = np.asarray(y_tune, dtype=int)
    if method == "uncalibrated":
        return tune_score, lock_score, True
    if len(np.unique(y)) < 2:
        return tune_score, lock_score, False
    if method == "sigmoid":
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        model.fit(tune_score.reshape(-1, 1), y)
        return model.predict_proba(tune_score.reshape(-1, 1))[:, 1], model.predict_proba(lock_score.reshape(-1, 1))[:, 1], True
    if method == "isotonic":
        if len(y) < 40 or min((y == 0).sum(), (y == 1).sum()) < 5:
            return tune_score, lock_score, False
        model = IsotonicRegression(out_of_bounds="clip")
        model.fit(tune_score, y)
        return model.predict(tune_score), model.predict(lock_score), True
    raise ValueError(method)


def evaluate_candidate(
    candidate: UnifiedCandidate,
    seed: int,
    get_cached: Any,
    importance_order: list[str],
    shift_features: list[str],
    drop_map: dict[str, list[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    frames, features, cats, pools, _schema = get_cached(candidate.feature_recipe)
    split_frames, heldout_ids, split_audit = make_prior_splits(frames, seed)
    dropped = resolve_drop_features(candidate.name, shift_features, drop_map)
    local_features = [feature for feature in features if feature not in set(dropped)]
    local_cats = [col for col in cats if col in local_features]
    pool = pools[candidate.training_pool]
    train_df = pool[~pool[ID_COL].astype(str).isin(heldout_ids)].copy().reset_index(drop=True)
    train_prepared, selected, selected_cats, schema_extra = prepare_training(
        candidate,
        train_df,
        local_features,
        local_cats,
        importance_order,
        seed,
    )
    model = fit_model(candidate, train_prepared, selected, selected_cats, seed)
    model_id = f"{candidate.name}__seed{seed}__f1mcc"

    threshold_rows: list[dict[str, Any]] = []
    lockbox_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    fp_rows: list[dict[str, Any]] = []
    for panel in PANELS:
        tune_df = prepare_eval(candidate, split_frames[(panel, "threshold_tune")], schema_extra)
        lock_df = prepare_eval(candidate, split_frames[(panel, "lockbox_eval")], schema_extra)
        if tune_df.empty or lock_df.empty:
            continue
        tune_y = tune_df[TARGET_COL].astype(int).to_numpy()
        lock_y = lock_df[TARGET_COL].astype(int).to_numpy()
        raw_tune = predict_model(model, candidate, tune_df, selected)
        raw_lock = predict_model(model, candidate, lock_df, selected)
        for calibration in ["uncalibrated", "sigmoid", "isotonic"]:
            cal_tune, cal_lock, calibration_ok = calibrate_scores(calibration, tune_y, raw_tune, raw_lock, seed)
            if not calibration_ok:
                continue
            grid = threshold_grid(tune_y, cal_tune, panel)
            grid["candidate"] = candidate.name
            grid[MODEL_ID_COL] = model_id
            grid["model_type"] = candidate.model_type
            grid["feature_recipe"] = candidate.feature_recipe
            grid["training_pool"] = candidate.training_pool
            grid["feature_subset"] = candidate.feature_subset
            grid["use_target_encoding"] = candidate.use_target_encoding
            grid["seed"] = seed
            grid["calibration"] = calibration
            threshold_rows.extend(grid.to_dict("records"))

            mode_rows = []
            for mode in ["f1_mcc", "f1_only", "mcc_only", "precision_floor", "positive_rate_controlled"]:
                selected_threshold = select_threshold(grid, mode, panel)
                lock_metrics = metrics_from_scores(lock_y, cal_lock, float(selected_threshold["threshold"]))
                row = {
                    "candidate": candidate.name,
                    MODEL_ID_COL: model_id,
                    "model_type": candidate.model_type,
                    "feature_recipe": candidate.feature_recipe,
                    "training_pool": candidate.training_pool,
                    "feature_subset": candidate.feature_subset,
                    "use_target_encoding": candidate.use_target_encoding,
                    "seed": seed,
                    "panel": panel,
                    "threshold_mode": mode,
                    "calibration": calibration,
                    "threshold": float(selected_threshold["threshold"]),
                    "tune_f1": float(selected_threshold["f1"]),
                    "tune_mcc": float(selected_threshold["mcc"]),
                    "tune_precision": float(selected_threshold["precision"]),
                    "tune_recall": float(selected_threshold["recall"]),
                    "train_rows": int(len(train_prepared)),
                    **lock_metrics,
                }
                row["panel_f1_mcc"] = panel_f1_mcc(row["f1"], row["mcc"])
                mode_rows.append(row)
                lockbox_rows.append(row)
            primary = next(row for row in mode_rows if row["threshold_mode"] == "f1_mcc")
            fp_rows.append(
                {
                    "candidate": candidate.name,
                    MODEL_ID_COL: model_id,
                    "seed": seed,
                    "panel": panel,
                    "calibration": calibration,
                    "threshold": primary["threshold"],
                    "fp": primary["fp"],
                    "fn": primary["fn"],
                    "tp": primary["tp"],
                    "tn": primary["tn"],
                    "precision": primary["precision"],
                    "recall": primary["recall"],
                    "f1": primary["f1"],
                    "mcc": primary["mcc"],
                    "false_positive_rate": primary["fp"] / max(primary["fp"] + primary["tn"], 1),
                }
            )
            calibration_rows.append(
                {
                    "candidate": candidate.name,
                    MODEL_ID_COL: model_id,
                    "seed": seed,
                    "panel": panel,
                    "calibration": calibration,
                    "primary_threshold": primary["threshold"],
                    "lockbox_f1": primary["f1"],
                    "lockbox_mcc": primary["mcc"],
                    "lockbox_precision": primary["precision"],
                    "lockbox_recall": primary["recall"],
                    "lockbox_specificity": primary["specificity"],
                }
            )
    return threshold_rows, lockbox_rows, calibration_rows, fp_rows, split_audit


def summarize_lockbox(lockbox: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary = lockbox[lockbox["threshold_mode"] == "f1_mcc"].copy()
    seed_rows = []
    for keys, group in primary.groupby(
        [
            "candidate",
            MODEL_ID_COL,
            "model_type",
            "feature_recipe",
            "training_pool",
            "feature_subset",
            "use_target_encoding",
            "seed",
            "calibration",
        ],
        dropna=False,
    ):
        candidate, model_id, model_type, recipe, pool, subset, use_te, seed, calibration = keys
        by_panel = group.set_index("panel")
        if not set(PANELS).issubset(by_panel.index):
            continue
        macro_f1 = float(by_panel["f1"].mean())
        macro_mcc = float(by_panel["mcc"].mean())
        macro_precision = float(by_panel["precision"].mean())
        master_score = panel_f1_mcc(by_panel.loc["MASTER", "f1"], by_panel.loc["MASTER", "mcc"])
        pah_score = panel_f1_mcc(by_panel.loc["PAH", "f1"], by_panel.loc["PAH", "mcc"])
        objective = 0.35 * macro_f1 + 0.30 * macro_mcc + 0.15 * master_score + 0.10 * pah_score + 0.10 * macro_precision
        guardrail_pass = (
            by_panel.loc["MASTER", "precision"] >= 0.55
            and by_panel.loc["PAH", "recall"] >= 0.90
            and by_panel.loc["KANSER", "f1"] >= 0.80
            and by_panel.loc["CFTR", "f1"] >= 0.85
        )
        beats_baseline = (
            macro_mcc > BASELINE_MACRO_MCC
            or by_panel.loc["MASTER", "mcc"] > BASELINE_MASTER_MCC
            or by_panel.loc["PAH", "mcc"] > BASELINE_PAH_MCC
            or macro_f1 > BASELINE_MACRO_F1
        )
        seed_rows.append(
            {
                "candidate": candidate,
                MODEL_ID_COL: model_id,
                "model_type": model_type,
                "feature_recipe": recipe,
                "training_pool": pool,
                "feature_subset": subset,
                "use_target_encoding": use_te,
                "seed": seed,
                "calibration": calibration,
                "macro_f1": macro_f1,
                "macro_mcc": macro_mcc,
                "macro_precision": macro_precision,
                "macro_recall": float(by_panel["recall"].mean()),
                "macro_specificity": float(by_panel["specificity"].mean()),
                "master_f1": float(by_panel.loc["MASTER", "f1"]),
                "master_mcc": float(by_panel.loc["MASTER", "mcc"]),
                "master_precision": float(by_panel.loc["MASTER", "precision"]),
                "pah_f1": float(by_panel.loc["PAH", "f1"]),
                "pah_mcc": float(by_panel.loc["PAH", "mcc"]),
                "pah_recall": float(by_panel.loc["PAH", "recall"]),
                "kanser_f1": float(by_panel.loc["KANSER", "f1"]),
                "cftr_f1": float(by_panel.loc["CFTR", "f1"]),
                "f1_mcc_objective": objective,
                "guardrail_pass": bool(guardrail_pass),
                "beats_exported_router": bool(beats_baseline),
                "eligible_main": bool(guardrail_pass and beats_baseline),
            }
        )
    seed_summary = pd.DataFrame(seed_rows).sort_values(
        ["eligible_main", "f1_mcc_objective", "macro_mcc", "macro_f1"],
        ascending=False,
    )
    if seed_summary.empty:
        return seed_summary, pd.DataFrame()
    metric_cols = [
        "macro_f1",
        "macro_mcc",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
        "master_f1",
        "master_mcc",
        "master_precision",
        "pah_f1",
        "pah_mcc",
        "pah_recall",
        "kanser_f1",
        "cftr_f1",
        "f1_mcc_objective",
    ]
    summary = (
        seed_summary.groupby(
            ["candidate", "model_type", "feature_recipe", "training_pool", "feature_subset", "use_target_encoding", "calibration"],
            dropna=False,
        )
        .agg({**{col: "mean" for col in metric_cols}, "eligible_main": "max", "guardrail_pass": "mean", "beats_exported_router": "max"})
        .reset_index()
    )
    summary["guardrail_pass"] = (
        (summary["master_precision"] >= 0.55)
        & (summary["pah_recall"] >= 0.90)
        & (summary["kanser_f1"] >= 0.80)
        & (summary["cftr_f1"] >= 0.85)
    )
    summary["beats_exported_router"] = (
        (summary["macro_mcc"] > BASELINE_MACRO_MCC)
        | (summary["master_mcc"] > BASELINE_MASTER_MCC)
        | (summary["pah_mcc"] > BASELINE_PAH_MCC)
        | (summary["macro_f1"] > BASELINE_MACRO_F1)
    )
    summary["eligible_main"] = summary["guardrail_pass"] & summary["beats_exported_router"]
    summary = summary.sort_values(["eligible_main", "f1_mcc_objective", "macro_mcc"], ascending=False)
    return seed_summary, summary


def metric_validation_table() -> pd.DataFrame:
    y = np.array([1, 1, 0, 0])
    score = np.array([0.9, 0.4, 0.7, 0.1])
    row = metrics_from_scores(y, score, 0.5)
    row.update(
        {
            "case": "manual_binary_threshold",
            "expected_tp": 1,
            "expected_fp": 1,
            "expected_fn": 1,
            "expected_tn": 1,
            "expected_f1": 0.5,
            "expected_mcc": 0.0,
            "pass": row["tp"] == 1 and row["fp"] == 1 and row["fn"] == 1 and row["tn"] == 1 and abs(row["f1"] - 0.5) < 1e-12 and abs(row["mcc"]) < 1e-12,
        }
    )
    return pd.DataFrame([row])


def schema_clean(schema: dict[str, Any]) -> bool:
    features = set(schema.get("feature_columns", []))
    return ID_COL not in features and TARGET_COL not in features


def export_catboost_candidate(
    candidate: UnifiedCandidate,
    seed: int,
    get_cached: Any,
    importance_order: list[str],
    output_dir: Path,
    model_name: str,
    dropped_features: list[str],
) -> dict[str, Any]:
    frames, features, cats, pools, schema = get_cached(candidate.feature_recipe)
    features = [feature for feature in features if feature not in set(dropped_features)]
    cats = [col for col in cats if col in features]
    train_df = pools[candidate.training_pool]
    train_prepared, selected, selected_cats, schema_extra = prepare_training(
        candidate,
        train_df,
        features,
        cats,
        importance_order,
        seed,
    )
    model = fit_catboost(candidate, train_prepared, selected, selected_cats, seed)
    model_path = output_dir / "models" / f"{model_name}.cbm"
    schema_path = output_dir / "schemas" / f"{model_name}.json"
    model.save_model(str(model_path))
    out_schema = dict(schema)
    out_schema.update(schema_extra)
    out_schema["feature_columns"] = selected
    out_schema["categorical_columns"] = selected_cats
    out_schema["candidate"] = candidate.name
    out_schema["model_type"] = candidate.model_type
    out_schema["catboost_params"] = candidate.params
    out_schema["training_pool"] = candidate.training_pool
    out_schema["training_seed"] = int(seed)
    out_schema["f1_mcc_prior_search_dropped_features"] = dropped_features
    write_json(schema_path, out_schema)
    return {
        "candidate": candidate.name,
        "seed": int(seed),
        "model_id": f"{candidate.name}__seed{seed}__f1mcc_export",
        "model_path": str(model_path),
        "schema_path": str(schema_path),
        "schema_clean": schema_clean(out_schema),
    }


def build_router_manifest(exports: dict[str, dict[str, Any]], thresholds: dict[str, float], output_dir: Path, fallback: bool) -> dict[str, Any]:
    def member(panel: str) -> dict[str, Any]:
        row = exports[panel]
        return {
            "candidate": row["candidate"],
            "seed": int(row["seed"]),
            "model_id": row["model_id"],
            "model_path": row["model_path"],
            "schema_path": row["schema_path"],
            "weight": 1.0,
            "selection_rank": 1,
        }

    return {
        "base_dir": str(ROOT.resolve()),
        "selection_summary": {
            "selected_candidate": "f1_mcc_prior_search_router",
            "selected_model_type": "PanelRouterSingleMemberEnsembles",
            "selection_reason": "eligible F1-MCC prior search winner" if not fallback else "fallback_to_exported_panel_router",
            "package_mode": "MASTER global fallback plus panel-specific one-member ensembles",
            "output_dir": str(output_dir),
        },
        "global_ensemble": {"mode": "average", "members": [member("MASTER")]},
        "panel_ensembles": {
            "KANSER": {"mode": "average", "members": [member("KANSER")]},
            "PAH": {"mode": "average", "members": [member("PAH")]},
            "CFTR": {"mode": "average", "members": [member("CFTR")]},
        },
        "threshold_policy": {
            "primary_threshold": float(thresholds["MASTER"]),
            "global_threshold": float(thresholds["MASTER"]),
            "mcc_threshold": float(thresholds["MASTER"]),
            "panel_thresholds": {panel: float(thresholds[panel]) for panel in PANELS},
            "threshold_source": "official-prior threshold_tune f1_mcc median",
        },
    }


def build_final_manifest(
    candidate_summary: pd.DataFrame,
    lockbox: pd.DataFrame,
    candidates: list[UnifiedCandidate],
    get_cached: Any,
    importance_order: list[str],
    shift_features: list[str],
    drop_map: dict[str, list[str]],
    output_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    candidate_map = {candidate.name: candidate for candidate in candidates}
    primary = lockbox[(lockbox["threshold_mode"] == "f1_mcc") & (lockbox["calibration"] == "uncalibrated")].copy()
    primary = primary[primary["model_type"] == "CatBoost"]
    exports: dict[str, dict[str, Any]] = {}
    thresholds: dict[str, float] = {}
    router_rows = []

    accepted = not candidate_summary[candidate_summary["eligible_main"]].empty
    if accepted and not primary.empty:
        for panel in PANELS:
            panel_rows = primary[primary["panel"] == panel].sort_values(["panel_f1_mcc", "mcc", "f1"], ascending=False)
            if panel_rows.empty:
                accepted = False
                break
            best = panel_rows.iloc[0]
            candidate = candidate_map[str(best["candidate"])]
            dropped = resolve_drop_features(candidate.name, shift_features, drop_map)
            exports[panel] = export_catboost_candidate(
                candidate,
                int(best["seed"]),
                get_cached,
                importance_order,
                output_dir,
                f"f1mcc_router_{panel.lower()}_{candidate.name}_seed{int(best['seed'])}",
                dropped,
            )
            thresholds[panel] = float(best["threshold"])
            router_rows.append({**best.to_dict(), "exported": True})

    if not accepted or not exports:
        if BASELINE_ROUTER_MANIFEST.exists():
            shutil.copy2(BASELINE_ROUTER_MANIFEST, output_dir / "manifests" / "final_f1_mcc_router_manifest.json")
        return {
            "fallback": True,
            "source_manifest": str(BASELINE_ROUTER_MANIFEST),
            "selection_summary": {
                "selected_candidate": "deployable_panel_router_hidden_stress_best",
                "selected_model_type": "PanelRouterSingleMemberEnsembles",
                "selection_reason": "fallback_to_exported_panel_router",
                "package_mode": "new official-prior search did not beat guardrailed exported router",
            },
        }, pd.DataFrame(router_rows)

    manifest = build_router_manifest(exports, thresholds, output_dir, fallback=False)
    write_json(output_dir / "manifests" / "final_f1_mcc_router_manifest.json", manifest)
    return manifest, pd.DataFrame(router_rows)


def leakage_check_from_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    members = list(manifest.get("global_ensemble", {}).get("members", []))
    for ensemble in manifest.get("panel_ensembles", {}).values():
        members.extend(ensemble.get("members", []))
    rows = []
    for member in members:
        schema_path = Path(member["schema_path"])
        if not schema_path.is_absolute():
            schema_path = Path(manifest.get("base_dir", ROOT)) / schema_path
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        features = set(schema.get("feature_columns", []))
        rows.append(
            {
                "candidate": member.get("candidate"),
                "schema_path": str(schema_path),
                "feature_count": len(features),
                "has_variant_id_feature": ID_COL in features,
                "has_label_feature": TARGET_COL in features,
                "clean": ID_COL not in features and TARGET_COL not in features,
            }
        )
    return pd.DataFrame(rows)


def write_summary(output_dir: Path, candidate_summary: pd.DataFrame, router_before_after: pd.DataFrame, final_manifest: dict[str, Any]) -> None:
    lines = [
        "# F1-MCC Official Prior Search Summary",
        "",
        "Bu kosu model/preprocessing/threshold kararini resmi test oranina benzeyen validation lockbox uzerinden verir.",
        "",
    ]
    if not candidate_summary.empty:
        best = candidate_summary.iloc[0]
        lines.extend(
            [
                "## Best Search Candidate",
                "",
                f"- Candidate: `{best['candidate']}` calibration `{best['calibration']}`.",
                f"- Objective: `{best['f1_mcc_objective']:.4f}`.",
                f"- Macro F1/MCC/Precision: `{best['macro_f1']:.4f}` / `{best['macro_mcc']:.4f}` / `{best['macro_precision']:.4f}`.",
                f"- MASTER MCC/Precision: `{best['master_mcc']:.4f}` / `{best['master_precision']:.4f}`.",
                f"- PAH MCC/Recall: `{best['pah_mcc']:.4f}` / `{best['pah_recall']:.4f}`.",
                f"- Eligible main: `{bool(best['eligible_main'])}`.",
                "",
            ]
        )
    if not router_before_after.empty:
        lines.extend(["## Router Before / After", "", "| Metric | Before | After | Delta |", "|---|---:|---:|---:|"])
        for _, row in router_before_after.iterrows():
            lines.append(f"| {row['metric']} | {row['before_exported_router']:.4f} | {row['after_search']:.4f} | {row['delta']:.4f} |")
        lines.append("")
    lines.extend(
        [
            "## Final Manifest",
            "",
            f"- Selection reason: `{final_manifest.get('selection_summary', {}).get('selection_reason', final_manifest.get('source_manifest', 'fallback'))}`.",
            f"- Manifest: `outputs/f1_mcc_prior_search/manifests/final_f1_mcc_router_manifest.json`.",
        ]
    )
    (output_dir / "reports" / "f1_mcc_prior_search_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.screen_configs = min(args.screen_configs, 4)
    output_dir = args.output_dir.resolve()
    dirs = ensure_dirs(output_dir)
    seeds = safe_int_seed_list(args.seeds, args.smoke)

    data_root = args.data_root.resolve()
    raw_frames = read_inputs(discover_input_files(data_root))
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)
    importance_order = load_importance_order(data_root / "outputs" / "metrics" / "master_feature_importance.csv")
    hard_negative_ids = read_hard_negative_ids(data_root)
    shift_features = load_shift_features(args.adversarial_audit)
    get_cached = f1_cache_builder(raw_frames, base_features, categorical_cols, indicator_cols, hard_negative_ids, args.smoke)
    candidates, drop_map = f1_mcc_candidates(args.screen_configs, args.smoke)

    all_thresholds: list[dict[str, Any]] = []
    all_lockbox: list[dict[str, Any]] = []
    all_calibration: list[dict[str, Any]] = []
    all_fp: list[dict[str, Any]] = []
    split_audits: list[pd.DataFrame] = []
    total = max(1, len(candidates) * len(seeds))
    counter = 0
    for candidate in candidates:
        for seed in seeds:
            counter += 1
            print(f"[{counter}/{total}] {candidate.name} seed={seed}", flush=True)
            thresholds, lockbox, calibration, fp_rows, split_audit = evaluate_candidate(
                candidate,
                seed,
                get_cached,
                importance_order,
                shift_features,
                drop_map,
            )
            split_audit["seed"] = seed
            all_thresholds.extend(thresholds)
            all_lockbox.extend(lockbox)
            all_calibration.extend(calibration)
            all_fp.extend(fp_rows)
            split_audits.append(split_audit)

    threshold_df = pd.DataFrame(all_thresholds)
    lockbox_df = pd.DataFrame(all_lockbox)
    calibration_df = pd.DataFrame(all_calibration)
    fp_df = pd.DataFrame(all_fp)
    split_audit_df = pd.concat(split_audits, ignore_index=True) if split_audits else pd.DataFrame()
    threshold_df.to_csv(dirs["metrics"] / "threshold_sweep.csv", index=False)
    lockbox_df.to_csv(dirs["metrics"] / "seed_lockbox_scores.csv", index=False)
    calibration_df.to_csv(dirs["metrics"] / "calibration_ablation.csv", index=False)
    fp_df.to_csv(dirs["metrics"] / "fp_analysis.csv", index=False)
    split_audit_df.to_csv(dirs["metrics"] / "split_audit.csv", index=False)
    metric_validation_table().to_csv(dirs["metrics"] / "metric_validation.csv", index=False)

    seed_summary, candidate_summary = summarize_lockbox(lockbox_df)
    seed_summary.to_csv(dirs["metrics"] / "seed_objectives.csv", index=False)
    candidate_summary.to_csv(dirs["metrics"] / "candidate_summary.csv", index=False)

    final_manifest, router_rows = build_final_manifest(
        candidate_summary,
        lockbox_df,
        candidates,
        get_cached,
        importance_order,
        shift_features,
        drop_map,
        output_dir,
    )
    if not router_rows.empty:
        router_rows.to_csv(dirs["metrics"] / "selected_router_rows.csv", index=False)
    manifest_path = dirs["manifests"] / "final_f1_mcc_router_manifest.json"
    leakage = leakage_check_from_manifest(manifest_path)
    leakage.to_csv(dirs["metrics"] / "leakage_schema_check.csv", index=False)

    best = candidate_summary.iloc[0] if not candidate_summary.empty else pd.Series(dtype=object)
    after = {
        "macro_f1": float(best.get("macro_f1", BASELINE_MACRO_F1)),
        "macro_mcc": float(best.get("macro_mcc", BASELINE_MACRO_MCC)),
        "master_mcc": float(best.get("master_mcc", BASELINE_MASTER_MCC)),
        "pah_mcc": float(best.get("pah_mcc", BASELINE_PAH_MCC)),
    }
    before = {
        "macro_f1": BASELINE_MACRO_F1,
        "macro_mcc": BASELINE_MACRO_MCC,
        "master_mcc": BASELINE_MASTER_MCC,
        "pah_mcc": BASELINE_PAH_MCC,
    }
    router_before_after = pd.DataFrame(
        [
            {
                "metric": metric,
                "before_exported_router": before[metric],
                "after_search": after[metric],
                "delta": after[metric] - before[metric],
            }
            for metric in before
        ]
    )
    router_before_after.to_csv(dirs["metrics"] / "router_before_after.csv", index=False)
    write_json(
        dirs["manifests"] / "run_manifest.json",
        {
            "candidate_count": len(candidates),
            "seeds": seeds,
            "primary_objective": "0.35*macro_f1 + 0.30*macro_mcc + 0.15*MASTER_f1_mcc + 0.10*PAH_f1_mcc + 0.10*macro_precision",
            "baseline_exported_router": {
                "macro_f1": BASELINE_MACRO_F1,
                "macro_mcc": BASELINE_MACRO_MCC,
                "master_mcc": BASELINE_MASTER_MCC,
                "pah_mcc": BASELINE_PAH_MCC,
            },
            "final_manifest": str(manifest_path),
            "fallback": bool(final_manifest.get("fallback", False)),
        },
    )
    write_summary(output_dir, candidate_summary, router_before_after, final_manifest)
    print("\n=== F1-MCC Prior Search Complete ===")
    if not candidate_summary.empty:
        print(candidate_summary.head(10).to_string(index=False))
    print("Output:", output_dir)


if __name__ == "__main__":
    main()
