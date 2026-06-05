from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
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
from sklearn.model_selection import StratifiedGroupKFold

from hidden_test_strategy_experiments import (
    build_hidden_training_pools,
    read_hard_negative_ids,
)
from perfection_experiments import (
    OFFICIAL_RATIOS,
    THRESHOLD_GRID,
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
    load_importance_order,
)
from teknofest_report_pipeline import (
    SEED,
    discover_input_files,
    feature_columns,
    infer_categorical_columns,
    infer_missing_indicator_columns,
    read_inputs,
)
from unified_score_boost_experiments import (
    UnifiedCandidate,
    build_feature_frames,
    evaluate_candidate_seed,
    fit_catboost,
    prepare_training,
    target_prevalence,
)


BASE_PROXY = 0.868374
BASE_OFFICIAL_F1 = 0.588785
BASE_OFFICIAL_MCC = 0.521594
BASE_OFFICIAL_PRECISION = 0.480916
BASE_KANSER = 0.810811

ROBUST_PROXY = 0.859946
ROBUST_OFFICIAL_F1 = 0.600897
ROBUST_OFFICIAL_MCC = 0.540891
ROBUST_KANSER = 0.810811

TARGET_PRECISION_FLOOR = 0.48
TARGET_MIN_KANSER = 0.8000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report-derived tactical score sprint experiments.")
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/tactical_score_sprint"), type=Path)
    parser.add_argument("--seeds", default="7,404")
    parser.add_argument("--bootstrap-repeats", default=120, type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def parse_seeds(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "metrics": output_dir / "metrics",
        "models": output_dir / "models",
        "schemas": output_dir / "schemas",
        "calibrators": output_dir / "calibrators",
        "manifests": output_dir / "manifests",
        "predictions": output_dir / "predictions",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def metric_row(
    candidate: UnifiedCandidate,
    model_id: str,
    dataset: str,
    split_name: str,
    y_true: pd.Series | np.ndarray,
    score: np.ndarray,
    threshold: float,
    threshold_mode: str,
    seed: int | str,
    stage: str,
    train_rows: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    pred = labels_at_threshold(score, threshold)
    row = {
        "candidate": candidate.name,
        MODEL_ID_COL: model_id,
        "model_type": candidate.model_type,
        "feature_recipe": candidate.feature_recipe,
        "training_pool": candidate.training_pool,
        "feature_subset": candidate.feature_subset,
        "use_target_encoding": bool(candidate.use_target_encoding),
        "dataset": dataset,
        "split_name": split_name,
        "threshold_mode": threshold_mode,
        "threshold": float(threshold),
        "seed": seed,
        "stage": stage,
        "train_rows": int(train_rows),
        "eval_rows": int(len(y)),
        "label_0": int((y == 0).sum()),
        "label_1": int((y == 1).sum()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "pr_auc": safe_auc(average_precision_score, y, score),
        "roc_auc": safe_auc(roc_auc_score, y, score),
    }
    if extra:
        row.update(extra)
    return row


def evaluation_rows(
    candidate: UnifiedCandidate,
    model_id: str,
    dataset: str,
    split_name: str,
    y_true: pd.Series | np.ndarray,
    score: np.ndarray,
    seed: int | str,
    stage: str,
    train_rows: int,
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    f1_threshold, _ = best_threshold(y_true, score, "f1")
    mcc_threshold, _ = best_threshold(y_true, score, "mcc")
    return [
        metric_row(candidate, model_id, dataset, split_name, y_true, score, 0.5, "default_0_5", seed, stage, train_rows, extra),
        metric_row(candidate, model_id, dataset, split_name, y_true, score, f1_threshold, "f1_tuned", seed, stage, train_rows, extra),
        metric_row(candidate, model_id, dataset, split_name, y_true, score, mcc_threshold, "mcc_tuned", seed, stage, train_rows, extra),
    ]


def source_tactic_matrix() -> pd.DataFrame:
    rows = [
        ("adversarial validation", "TEKNOFEST optimizasyon PDF", "new_core", "medium", "Panel/domain shift feature audit and pruning."),
        ("adversarial-pruned features", "TEKNOFEST optimizasyon PDF", "new_core", "medium", "Remove top panel-separating features at top10/top25/top50."),
        ("density-ratio panel weighting", "TEKNOFEST optimizasyon PDF", "new_core", "medium", "Use adversarial panel probability as sample weight."),
        ("sigmoid calibration", "deep research + optimizasyon PDF", "new_core", "low", "Fit on held-out OOF-like balanced predictions only."),
        ("isotonic calibration", "deep research + optimizasyon PDF", "conditional", "medium", "Run only if calibration rows are sufficient."),
        ("bootstrap threshold", "deep research + optimizasyon PDF", "new_core", "low", "Choose stable F1/MCC/precision-floor threshold."),
        ("precision-floor threshold", "TEKNOFEST optimizasyon PDF", "new_core", "low", "Control false-positive pressure in benign-heavy validation."),
        ("OOF stacking", "deep research + optimizasyon PDF", "new_core", "medium", "Train logistic stacker only on out-of-fold prediction matrix."),
        ("CatBoost + ExtraTrees diversity", "raporlar + friend repo", "partly_done", "low", "Reuse as stack/ensemble diversity."),
        ("native NaN vs zero+flags", "TEKNOFEST optimizasyon PDF", "partly_done", "medium", "Existing score_max has nan variants; sprint keeps this as tracked tactic."),
        ("external bioinformatics scores", "PSR PDF", "not_feasible_current_csv", "high", "No gene/HGVS/coordinate mapping in anonymous CSV."),
        ("SMOTE/Focal Loss", "TEKNOFEST optimizasyon PDF", "rejected_default", "high", "Avoid synthetic genomic distribution distortion."),
    ]
    return pd.DataFrame(rows, columns=["tactic", "source", "status", "risk", "decision"])


def tactical_candidates(smoke: bool) -> list[UnifiedCandidate]:
    candidates = [
        UnifiedCandidate(
            "hidden_proxy_guard_scoremax_d5_l236",
            "CatBoost",
            {"iterations": 700, "depth": 5, "learning_rate": 0.018, "l2_leaf_reg": 36.0, "random_strength": 1.5, "bagging_temperature": 1.0, "auto_class_weights": "Balanced"},
            "score_max_stats",
            "kanser_guarded_panel_weighted",
            True,
            "top300",
        ),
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
            "tactical_official_hardened_d4",
            "CatBoost",
            {"iterations": 650, "depth": 4, "learning_rate": 0.025, "l2_leaf_reg": 28.0, "random_strength": 3.0, "bagging_temperature": 1.0},
            "score_max_stats",
            "official_hardened_all_labeled",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "tactical_density_ratio_scoremax_d4",
            "CatBoost",
            {"iterations": 650, "depth": 4, "learning_rate": 0.025, "l2_leaf_reg": 30.0, "random_strength": 3.0, "bagging_temperature": 1.0, "auto_class_weights": "Balanced"},
            "score_max_stats",
            "density_ratio_panel_weighted",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "tactical_extratrees_friend_pairs",
            "ExtraTrees",
            {"n_estimators": 600 if not smoke else 180, "min_samples_leaf": 2},
            "friend_pairs_plus_ours",
            "target_prevalence_weighted_all",
            False,
            "top300",
        ),
    ]
    if smoke:
        return [candidates[0], candidates[1], candidates[-1]]
    return candidates


def add_density_ratio_pool(
    frames: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    pools: dict[str, pd.DataFrame],
    smoke: bool,
) -> dict[str, pd.DataFrame]:
    output = dict(pools)
    pool = output["all_labeled_dedup"].copy()
    if pool.empty:
        output["density_ratio_panel_weighted"] = pool
        return output

    cat_indices = [features.index(col) for col in categorical_cols if col in features]
    master = frames["MASTER"].copy()
    master_ids = set(master[ID_COL].astype(str))
    weights = np.ones(len(pool), dtype=float)
    for panel in PANEL_NAMES:
        panel_df = frames[panel][~frames[panel][ID_COL].astype(str).isin(master_ids)].copy()
        left = master.copy()
        left["__domain"] = 0
        right = panel_df.copy()
        right["__domain"] = 1
        domain_df = pd.concat([left, right], ignore_index=True)
        if domain_df["__domain"].nunique() < 2:
            continue
        if smoke and len(domain_df) > 900:
            domain_df = pd.concat(
                [
                    domain_df[domain_df["__domain"] == 0].sample(
                        min(int((domain_df["__domain"] == 0).sum()), 450),
                        random_state=SEED,
                    ),
                    domain_df[domain_df["__domain"] == 1].sample(
                        min(int((domain_df["__domain"] == 1).sum()), 450),
                        random_state=SEED,
                    ),
                ],
                ignore_index=True,
            )
        y = domain_df["__domain"].astype(int)
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="AUC",
            iterations=80 if smoke else 150,
            depth=4,
            learning_rate=0.05,
            l2_leaf_reg=12,
            auto_class_weights="Balanced",
            random_seed=SEED + len(panel),
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(domain_df[features], y, cat_features=cat_indices)
        panel_prob = model.predict_proba(pool[features])[:, 1]
        ratio = panel_prob / np.clip(1.0 - panel_prob, 1e-4, None)
        ratio = np.clip(ratio, 0.35, 4.0)
        ratio = ratio / max(float(np.median(ratio)), 1e-6)
        weights *= np.sqrt(np.clip(ratio, 0.5, 2.5))
    weights = np.clip(weights, 0.35, 4.0)
    weights = weights / max(float(np.mean(weights)), 1e-6)
    pool[SAMPLE_WEIGHT_COL] = weights
    output["density_ratio_panel_weighted"] = pool
    return output


def feature_cache_builder(
    raw_frames: dict[str, pd.DataFrame],
    base_features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    hard_negative_ids: set[str],
    smoke: bool,
) -> Any:
    cache: dict[str, tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, pd.DataFrame], dict[str, Any]]] = {}

    def get(recipe: str):
        if recipe not in cache:
            frames, features, cats, schema = build_feature_frames(
                raw_frames,
                base_features,
                categorical_cols,
                indicator_cols,
                recipe,
            )
            pools = build_hidden_training_pools(frames, hard_negative_ids)
            if recipe == "score_max_stats":
                pools = add_density_ratio_pool(frames, features, cats, pools, smoke)
            cache[recipe] = (frames, features, cats, pools, schema)
        return cache[recipe]

    return get


def run_adversarial_validation(
    frames: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    smoke: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cat_indices = [features.index(col) for col in categorical_cols if col in features]
    master = frames["MASTER"].copy()
    master_ids = set(master[ID_COL].astype(str))
    for panel in PANEL_NAMES:
        panel_df = frames[panel][~frames[panel][ID_COL].astype(str).isin(master_ids)].copy()
        left = master.copy()
        left["__domain"] = 0
        right = panel_df.copy()
        right["__domain"] = 1
        df = pd.concat([left, right], ignore_index=True)
        if smoke and len(df) > 900:
            df = pd.concat(
                [
                    df[df["__domain"] == 0].sample(
                        min(int((df["__domain"] == 0).sum()), 450),
                        random_state=SEED,
                    ),
                    df[df["__domain"] == 1].sample(
                        min(int((df["__domain"] == 1).sum()), 450),
                        random_state=SEED,
                    ),
                ],
                ignore_index=True,
            )
        y = df["__domain"].astype(int)
        n_splits = min(3, int(y.value_counts().min()))
        if n_splits < 2:
            continue
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        scores = np.zeros(len(df), dtype=float)
        importances = np.zeros(len(features), dtype=float)
        for fold, (train_idx, valid_idx) in enumerate(splitter.split(df, y, df[ID_COL].astype(str)), start=1):
            model = CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="AUC",
                iterations=90 if smoke else 180,
                depth=4,
                learning_rate=0.05,
                l2_leaf_reg=12,
                auto_class_weights="Balanced",
                random_seed=SEED + fold,
                verbose=False,
                allow_writing_files=False,
            )
            model.fit(df.iloc[train_idx][features], y.iloc[train_idx], cat_features=cat_indices)
            scores[valid_idx] = model.predict_proba(df.iloc[valid_idx][features])[:, 1]
            importances += np.asarray(model.get_feature_importance(), dtype=float)
        auc = safe_auc(roc_auc_score, y, scores)
        importances /= n_splits
        order = np.argsort(-importances)[:40]
        for rank, idx in enumerate(order, start=1):
            rows.append(
                {
                    "panel": panel,
                    "domain_auc": auc,
                    "rows": int(len(df)),
                    "panel_rows": int((y == 1).sum()),
                    "master_rows": int((y == 0).sum()),
                    "rank": rank,
                    "feature": features[idx],
                    "importance": float(importances[idx]),
                }
            )
    return pd.DataFrame(rows)


def top_shift_features(adversarial: pd.DataFrame, n: int) -> list[str]:
    if adversarial.empty:
        return []
    return (
        adversarial.groupby("feature")["importance"]
        .mean()
        .sort_values(ascending=False)
        .head(n)
        .index.astype(str)
        .tolist()
    )


def run_candidate_evaluations(
    candidates: list[UnifiedCandidate],
    seeds: list[int],
    get_cached: Any,
    importance_order: list[str],
    metrics_dir: Path,
    predictions_dir: Path,
    stage: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    total = len(candidates) * len(seeds)
    counter = 0
    for candidate in candidates:
        frames, features, cats, pools, _schema = get_cached(candidate.feature_recipe)
        for seed in seeds:
            counter += 1
            print(f"[{stage} {counter}/{total}] {candidate.name} seed={seed}", flush=True)
            r, p = evaluate_candidate_seed(candidate, seed, stage, frames, pools, features, cats, importance_order)
            rows.extend(r)
            predictions.extend(p)
            pd.DataFrame(rows).to_csv(metrics_dir / f"{stage}_metrics_partial.csv", index=False)
    metrics = pd.DataFrame(rows)
    pred_df = pd.DataFrame(predictions)
    metrics.to_csv(metrics_dir / f"{stage}_metrics.csv", index=False)
    pred_df.to_csv(predictions_dir / f"{stage}_prediction_pool.csv", index=False)
    return metrics, pred_df


def run_pruning_ablation(
    base_candidates: list[UnifiedCandidate],
    shift_features: list[str],
    seeds: list[int],
    get_cached: Any,
    importance_order: list[str],
    smoke: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    preds: list[dict[str, Any]] = []
    prune_sizes = [10] if smoke else [10, 25, 50]
    candidates = base_candidates[:1] if smoke else base_candidates[:2]
    for candidate in candidates:
        frames, features, cats, pools, _schema = get_cached(candidate.feature_recipe)
        for prune_n in prune_sizes:
            drop = set(shift_features[:prune_n])
            pruned_features = [feature for feature in features if feature not in drop]
            pruned_cats = [col for col in cats if col in pruned_features]
            pruned_candidate = replace(candidate, name=f"{candidate.name}_advprune_top{prune_n}")
            for seed in seeds:
                print(f"[prune] {pruned_candidate.name} seed={seed}", flush=True)
                r, p = evaluate_candidate_seed(
                    pruned_candidate,
                    seed,
                    "advprune",
                    frames,
                    pools,
                    pruned_features,
                    pruned_cats,
                    importance_order,
                )
                for row in r:
                    row["pruned_feature_count"] = prune_n
                    row["pruned_features"] = "|".join(shift_features[:prune_n])
                rows.extend(r)
                preds.extend(p)
    return pd.DataFrame(rows), pd.DataFrame(preds)


def precision_floor_threshold(y_true: np.ndarray, score: np.ndarray, floor: float) -> tuple[float, dict[str, float]]:
    best: tuple[float, float, float, float, float] | None = None
    fallback: tuple[float, float, float, float, float] | None = None
    for threshold in THRESHOLD_GRID:
        pred = labels_at_threshold(score, float(threshold))
        precision = float(precision_score(y_true, pred, zero_division=0))
        recall = float(recall_score(y_true, pred, zero_division=0))
        f1 = float(f1_score(y_true, pred, zero_division=0))
        mcc = float(matthews_corrcoef(y_true, pred))
        item = (f1, mcc, precision, recall, float(threshold))
        if fallback is None or (precision, f1, mcc) > (fallback[2], fallback[0], fallback[1]):
            fallback = item
        if precision >= floor and (best is None or (f1, mcc, precision) > (best[0], best[1], best[2])):
            best = item
    selected = best or fallback or (0.0, 0.0, 0.0, 0.0, 0.5)
    return selected[4], {
        "f1": selected[0],
        "mcc": selected[1],
        "precision": selected[2],
        "recall": selected[3],
    }


def run_threshold_bootstrap(predictions: pd.DataFrame, candidates: list[str], repeats: int, smoke: bool) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, Any]] = []
    target = predictions[
        (predictions["candidate"].isin(candidates))
        & (predictions["dataset"] == "MASTER")
        & (predictions["split_name"] == "official_like_master")
    ].copy()
    if target.empty:
        return pd.DataFrame()
    repeats = min(repeats, 25) if smoke else repeats
    for (candidate, model_id, seed), group in target.groupby(["candidate", MODEL_ID_COL, "seed"], dropna=False):
        y = group["label"].astype(int).to_numpy()
        score = group["score"].to_numpy(float)
        if len(np.unique(y)) < 2:
            continue
        for rep in range(repeats):
            idx = rng.integers(0, len(y), size=len(y))
            yy = y[idx]
            ss = score[idx]
            if len(np.unique(yy)) < 2:
                continue
            f1_t, _ = best_threshold(yy, ss, "f1")
            mcc_t, _ = best_threshold(yy, ss, "mcc")
            pf_t, pf_m = precision_floor_threshold(yy, ss, TARGET_PRECISION_FLOOR)
            for mode, threshold in [("f1_bootstrap", f1_t), ("mcc_bootstrap", mcc_t), ("precision_floor", pf_t)]:
                pred = labels_at_threshold(ss, threshold)
                rows.append(
                    {
                        "candidate": candidate,
                        MODEL_ID_COL: model_id,
                        "seed": seed,
                        "replicate": rep,
                        "threshold_mode": mode,
                        "threshold": float(threshold),
                        "precision": float(precision_score(yy, pred, zero_division=0)),
                        "recall": float(recall_score(yy, pred, zero_division=0)),
                        "f1": float(f1_score(yy, pred, zero_division=0)),
                        "mcc": float(matthews_corrcoef(yy, pred)),
                        "precision_floor_met": bool(mode != "precision_floor" or pf_m["precision"] >= TARGET_PRECISION_FLOOR),
                    }
                )
    return pd.DataFrame(rows)


def fit_calibrator(train: pd.DataFrame, method: str) -> Any | None:
    y = train["label"].astype(int).to_numpy()
    score = train["score"].to_numpy(float)
    if len(train) < 40 or len(np.unique(y)) < 2 or min(np.bincount(y)) < 10:
        return None
    if method == "sigmoid":
        model = LogisticRegression(C=1.0, solver="lbfgs", random_state=SEED)
        model.fit(score.reshape(-1, 1), y)
        return model
    if method == "isotonic":
        if len(train) < 120 or min(np.bincount(y)) < 25:
            return None
        model = IsotonicRegression(out_of_bounds="clip")
        model.fit(score, y)
        return model
    raise ValueError(method)


def apply_calibrator(model: Any, score: np.ndarray, method: str) -> np.ndarray:
    if method == "sigmoid":
        return model.predict_proba(score.reshape(-1, 1))[:, 1]
    return np.asarray(model.predict(score), dtype=float)


def run_calibration_ablation(predictions: pd.DataFrame, candidates: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (candidate, model_id, seed), group in predictions[predictions["candidate"].isin(candidates)].groupby(["candidate", MODEL_ID_COL, "seed"], dropna=False):
        base_train = group[(group["dataset"] == "MASTER") & (group["split_name"] == "balanced_like_train")].copy()
        if base_train.empty:
            continue
        eval_groups = group[
            ((group["dataset"] == "MASTER") & (group["split_name"] == "official_like_master"))
            | ((group["dataset"].isin(PANEL_NAMES)) & (group["split_name"] == "panel_no_overlap"))
        ].copy()
        for (dataset, split), eval_df in eval_groups.groupby(["dataset", "split_name"], dropna=False):
            eval_ids = set(eval_df[ID_COL].astype(str))
            train = base_train[~base_train[ID_COL].astype(str).isin(eval_ids)].copy()
            for method in ["sigmoid", "isotonic"]:
                calibrator = fit_calibrator(train, method)
                if calibrator is None:
                    continue
                calibrated = apply_calibrator(calibrator, eval_df["score"].to_numpy(float), method)
                fake = UnifiedCandidate(
                    f"{candidate}_cal_{method}",
                    "CalibratedPosthoc",
                    {},
                    method,
                    "posthoc",
                    False,
                )
                rows.extend(
                    evaluation_rows(
                        fake,
                        f"{model_id}__cal_{method}",
                        dataset,
                        split,
                        eval_df["label"].astype(int),
                        calibrated,
                        seed,
                        "calibration",
                        len(train),
                        {"source_candidate": candidate, "calibration_method": method},
                    )
                )
    return pd.DataFrame(rows)


def pivot_scores(df: pd.DataFrame, candidates: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    subset = df[df["candidate"].isin(candidates)].copy()
    if subset.empty:
        return pd.DataFrame(), pd.Series(dtype=int)
    subset["stack_key"] = subset["seed"].astype(str) + ":" + subset[ID_COL].astype(str)
    pivot = subset.pivot_table(index="stack_key", columns="candidate", values="score", aggfunc="mean")
    labels = subset.groupby("stack_key")["label"].first().astype(int).loc[pivot.index]
    return pivot, labels


def run_stacking_oof(predictions: pd.DataFrame, candidates: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    train_source = predictions[
        (predictions["candidate"].isin(candidates))
        & (predictions["dataset"] == "MASTER")
        & (predictions["split_name"] == "balanced_like_train")
    ].copy()
    if train_source.empty or len(candidates) < 2:
        return pd.DataFrame()
    for dataset, split in [("MASTER", "official_like_master"), *[(panel, "panel_no_overlap") for panel in PANEL_NAMES]]:
        eval_source = predictions[
            (predictions["candidate"].isin(candidates))
            & (predictions["dataset"] == dataset)
            & (predictions["split_name"] == split)
        ].copy()
        if eval_source.empty:
            continue
        eval_ids = set(eval_source[ID_COL].astype(str))
        local_train = train_source[~train_source[ID_COL].astype(str).isin(eval_ids)].copy()
        x_train, y_train = pivot_scores(local_train, candidates)
        x_eval, y_eval = pivot_scores(eval_source, candidates)
        usable = [col for col in x_train.columns if col in x_eval.columns]
        if len(usable) < 2 or y_train.nunique() < 2:
            continue
        means = x_train[usable].mean()
        xtr = x_train[usable].fillna(means)
        xev = x_eval[usable].fillna(means)
        stacker = LogisticRegression(C=0.5, solver="lbfgs", random_state=SEED, max_iter=1000)
        stacker.fit(xtr, y_train)
        stack_score = stacker.predict_proba(xev)[:, 1]
        avg_score = xev.mean(axis=1).to_numpy(float)
        for name, model_type, score in [
            ("tactical_oof_stacking", "OOFStacking", stack_score),
            ("tactical_probability_average", "OOFAverage", avg_score),
        ]:
            fake = UnifiedCandidate(name, model_type, {}, "stacking", "prediction_pool", False)
            rows.extend(
                evaluation_rows(
                    fake,
                    f"{name}__{dataset}_{split}",
                    dataset,
                    split,
                    y_eval,
                    score,
                    "stack",
                    "stacking",
                    len(xtr),
                    {"stack_base_candidates": "|".join(usable)},
                )
            )
    return pd.DataFrame(rows)


def summarize_tactical(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if metrics.empty:
        return pd.DataFrame()
    for (candidate, model_id, seed), group in metrics.groupby(["candidate", MODEL_ID_COL, "seed"], dropna=False):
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
        panel = group[
            (group["dataset"].isin(PANEL_NAMES))
            & (group["split_name"] == "panel_no_overlap")
            & (group["threshold_mode"] == "default_0_5")
        ]
        panel_by_name = panel.groupby("dataset")["f1"].mean().to_dict()
        balanced_f1 = float(balanced["f1"].mean()) if not balanced.empty else np.nan
        official_f1 = float(official["f1"].mean()) if not official.empty else np.nan
        official_mcc = float(official["mcc"].mean()) if not official.empty else np.nan
        official_precision = float(official["precision"].mean()) if not official.empty else np.nan
        panel_mean = float(panel["f1"].mean()) if not panel.empty else np.nan
        proxy = 0.5 * balanced_f1 + 0.5 * panel_mean if not np.isnan(balanced_f1) and not np.isnan(panel_mean) else np.nan
        kanser = panel_by_name.get("KANSER", np.nan)
        proxy_track = bool(
            not np.isnan(proxy)
            and proxy > BASE_PROXY
            and kanser >= BASE_KANSER
            and official_mcc >= BASE_OFFICIAL_MCC
            and official_precision >= TARGET_PRECISION_FLOOR
        )
        robust_track = bool(
            not np.isnan(proxy)
            and official_f1 > ROBUST_OFFICIAL_F1
            and official_mcc > ROBUST_OFFICIAL_MCC
            and kanser >= TARGET_MIN_KANSER
            and proxy >= ROBUST_PROXY
        )
        rows.append(
            {
                "candidate": candidate,
                MODEL_ID_COL: model_id,
                "seed": seed,
                "model_type": group["model_type"].iloc[0],
                "stage": group["stage"].iloc[0],
                "balanced_master_f1": balanced_f1,
                "official_like_f1": official_f1,
                "official_like_mcc": official_mcc,
                "official_like_precision": official_precision,
                "panel_no_overlap_default_mean_f1": panel_mean,
                "kanser_f1": kanser,
                "pah_f1": panel_by_name.get("PAH", np.nan),
                "cftr_f1": panel_by_name.get("CFTR", np.nan),
                "worst_panel_f1": min(panel_by_name.values()) if panel_by_name else np.nan,
                "leaderboard_proxy": proxy,
                "proxy_track_pass": proxy_track,
                "robust_track_pass": robust_track,
                "diagnostic_only": bool(not np.isnan(kanser) and kanser < TARGET_MIN_KANSER),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["decision_score"] = (
        out["leaderboard_proxy"].fillna(0.0) * 0.35
        + out["official_like_f1"].fillna(0.0) * 0.25
        + out["official_like_mcc"].fillna(0.0) * 0.20
        + out["worst_panel_f1"].fillna(0.0) * 0.20
    )
    out.loc[out["diagnostic_only"], "decision_score"] -= 0.08
    return out.sort_values(["proxy_track_pass", "robust_track_pass", "decision_score", "leaderboard_proxy"], ascending=False)


def export_custom_catboost(
    candidate: UnifiedCandidate,
    seed: int,
    dropped_features: list[str],
    raw_frames: dict[str, pd.DataFrame],
    base_features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    hard_negative_ids: set[str],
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
    features = [feature for feature in features if feature not in set(dropped_features)]
    cats = [col for col in cats if col in features]
    pools = build_hidden_training_pools(frames, hard_negative_ids)
    pool = pools[candidate.training_pool]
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
    model.save_model(str(model_path))
    schema.update(schema_extra)
    schema["feature_columns"] = selected
    schema["categorical_columns"] = selected_cats
    schema["candidate"] = candidate.name
    schema["model_type"] = candidate.model_type
    schema["catboost_params"] = candidate.params
    schema["training_pool"] = candidate.training_pool
    schema["training_seed"] = seed
    schema["tactical_dropped_features"] = dropped_features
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


def simple_markdown_table(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in df.astype(object).where(pd.notna(df), "").to_dict("records"):
        values = []
        for col in cols:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def write_summary(output_dir: Path, summary: pd.DataFrame, adversarial: pd.DataFrame) -> None:
    lines = [
        "# Tactical Score Sprint Summary",
        "",
        "Bu klasor teslim raporu degil; raporlardan cikan denenebilir skor taktiklerinin sonucudur.",
        "",
        "## Best Rows",
        "",
    ]
    if summary.empty:
        lines.append("Aday ozeti uretilemedi.")
    else:
        display = summary.head(10)[
            [
                "candidate",
                "seed",
                "stage",
                "leaderboard_proxy",
                "official_like_f1",
                "official_like_mcc",
                "official_like_precision",
                "kanser_f1",
                "proxy_track_pass",
                "robust_track_pass",
            ]
        ]
        lines.extend(simple_markdown_table(display))
    lines.extend(["", "## Adversarial Validation", ""])
    if adversarial.empty:
        lines.append("Adversarial validation uretilemedi.")
    else:
        aucs = adversarial.groupby("panel")["domain_auc"].first().reset_index()
        lines.extend(simple_markdown_table(aucs))
    (output_dir / "tactical_score_sprint_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.bootstrap_repeats = min(args.bootstrap_repeats, 25)
    seeds = parse_seeds(args.seeds)
    if args.smoke:
        seeds = seeds[:1]

    output_dir = args.output_dir.resolve()
    dirs = ensure_dirs(output_dir)
    source_tactic_matrix().to_csv(dirs["metrics"] / "source_tactic_matrix.csv", index=False)
    optional_dependency_status().to_csv(dirs["metrics"] / "optional_dependency_status.csv", index=False)

    root = args.data_root.resolve()
    raw_frames = read_inputs(discover_input_files(root))
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)
    importance_order = load_importance_order(root / "outputs/metrics/master_feature_importance.csv")
    hard_negative_ids = read_hard_negative_ids(root)
    get_cached = feature_cache_builder(raw_frames, base_features, categorical_cols, indicator_cols, hard_negative_ids, args.smoke)

    score_frames, score_features, score_cats, _score_pools, _score_schema = get_cached("score_max_stats")
    adversarial = run_adversarial_validation(score_frames, score_features, score_cats, args.smoke)
    adversarial.to_csv(dirs["metrics"] / "adversarial_validation.csv", index=False)
    shift_features = top_shift_features(adversarial, 50)

    candidates = tactical_candidates(args.smoke)
    base_metrics, base_predictions = run_candidate_evaluations(
        candidates,
        seeds,
        get_cached,
        importance_order,
        dirs["metrics"],
        dirs["predictions"],
        "base",
    )

    catboost_base = [candidate for candidate in candidates if candidate.model_type == "CatBoost"]
    prune_metrics, prune_predictions = run_pruning_ablation(
        catboost_base,
        shift_features,
        seeds,
        get_cached,
        importance_order,
        args.smoke,
    )
    prune_summary = summarize_tactical(prune_metrics)
    prune_summary.to_csv(dirs["metrics"] / "feature_pruning_ablation.csv", index=False)

    all_predictions = pd.concat([base_predictions, prune_predictions], ignore_index=True)
    all_predictions.to_csv(dirs["predictions"] / "validation_prediction_pool.csv", index=False)

    selected_for_posthoc = summarize_tactical(base_metrics).head(4)["candidate"].dropna().astype(str).tolist()
    calibration = run_calibration_ablation(all_predictions, selected_for_posthoc)
    calibration.to_csv(dirs["metrics"] / "calibration_ablation.csv", index=False)

    threshold_boot = run_threshold_bootstrap(all_predictions, selected_for_posthoc, args.bootstrap_repeats, args.smoke)
    threshold_boot.to_csv(dirs["metrics"] / "threshold_bootstrap.csv", index=False)

    stack_candidates = selected_for_posthoc[:4]
    stacking = run_stacking_oof(all_predictions, stack_candidates)
    stacking.to_csv(dirs["metrics"] / "stacking_oof_metrics.csv", index=False)

    all_metrics = pd.concat([base_metrics, prune_metrics, calibration, stacking], ignore_index=True)
    all_metrics.to_csv(dirs["metrics"] / "all_tactical_metrics.csv", index=False)
    summary = summarize_tactical(all_metrics)
    summary.to_csv(dirs["metrics"] / "tactical_candidate_summary.csv", index=False)

    finalist_manifest: dict[str, Any] = {
        "base_proxy": BASE_PROXY,
        "robust_proxy": ROBUST_PROXY,
        "shift_features_top50": shift_features,
        "exports": [],
    }
    exportable = summary[
        (summary["model_type"] == "CatBoost")
        & (summary["stage"].isin(["base", "advprune"]))
        & (~summary["diagnostic_only"])
    ].copy()
    if not exportable.empty:
        best = exportable.iloc[0]
        candidate_name = str(best["candidate"])
        base_name = candidate_name.split("_advprune_top")[0]
        candidate_map = {candidate.name: candidate for candidate in catboost_base}
        candidate = candidate_map.get(base_name)
        dropped: list[str] = []
        if "_advprune_top" in candidate_name:
            prune_n = int(candidate_name.rsplit("_advprune_top", 1)[1])
            dropped = shift_features[:prune_n]
            candidate = replace(candidate, name=candidate_name) if candidate is not None else None
        if candidate is not None:
            export = export_custom_catboost(
                candidate,
                int(best["seed"]),
                dropped,
                raw_frames,
                base_features,
                categorical_cols,
                indicator_cols,
                hard_negative_ids,
                importance_order,
                output_dir,
                "best_tactical_single",
            )
            finalist_manifest["exports"].append(export)
            threshold_source = all_metrics[
                (all_metrics["candidate"] == candidate_name)
                & (all_metrics["dataset"] == "MASTER")
                & (all_metrics["split_name"] == "official_like_master")
                & (all_metrics["threshold_mode"] == "f1_tuned")
            ]
            global_threshold = float(threshold_source["threshold"].median()) if not threshold_source.empty else 0.5
            policy = {
                "primary_threshold": 0.5,
                "global_threshold": global_threshold,
                "mcc_threshold": global_threshold,
                "panel_thresholds": {"MASTER": global_threshold},
                "threshold_sources": {
                    "global_threshold": "tactical sprint official_like_master f1_tuned median",
                    "panel_thresholds": "not promoted unless bootstrap proves stable",
                },
            }
            for panel in PANEL_NAMES:
                policy["panel_thresholds"][panel] = global_threshold
            write_json(dirs["metrics"] / "best_tactical_threshold_policy.json", policy)
    write_json(dirs["manifests"] / "finalist_manifest.json", finalist_manifest)
    write_summary(output_dir, summary, adversarial)

    print(f"Tactical score sprint written to {output_dir}")
    if not summary.empty:
        best = summary.iloc[0]
        print(
            "Best tactical row: "
            f"{best['candidate']} seed={best['seed']} proxy={best['leaderboard_proxy']:.4f} "
            f"official={best['official_like_f1']:.4f}/{best['official_like_mcc']:.4f} "
            f"KANSER={best['kanser_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
