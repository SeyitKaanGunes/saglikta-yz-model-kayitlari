from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from hidden_test_strategy_experiments import (
    build_hidden_training_pools,
    correlation_pruned_model_ids,
    hidden_candidate_grid,
    leakage_schema_check,
    precision_guard_thresholds,
    read_hard_negative_ids,
    sanitize_name,
)
from perfection_experiments import (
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
from tactical_score_sprint import (
    optional_dependency_status,
    run_adversarial_validation,
    run_calibration_ablation,
    run_stacking_oof,
    run_threshold_bootstrap,
    source_tactic_matrix,
    top_shift_features,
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
    candidate_lookup,
    evaluate_candidate_seed,
    fit_catboost,
    prepare_training,
    top_unique_candidates,
    validation_sets,
)


PROXY_ANCHOR = 0.8684
PROXY_ANCHOR_EXACT = 0.868374
PROXY_OFFICIAL_F1 = 0.588785
PROXY_OFFICIAL_MCC = 0.521594
PROXY_KANSER = 0.810811

ROBUST_PROXY = 0.859946
ROBUST_OFFICIAL_F1 = 0.600897
ROBUST_OFFICIAL_MCC = 0.540891
ROBUST_KANSER = 0.810811

TARGET_MIN_KANSER = 0.8000
TARGET_MIN_PRECISION = 0.48

SCREEN_SEEDS = [7, 404, 2026, 13, 42, 101, 202, 777]
FINAL_SEEDS = [7, 13, 42, 101, 202, 404, 777, 2026]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Integrated tactical night run for hidden-test-oriented scoring.")
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/integrated_tactical_night_run"), type=Path)
    parser.add_argument("--run-name", default="", help="Optional run subdirectory, e.g. night_run.")
    parser.add_argument("--screen-configs", default=60, type=int)
    parser.add_argument("--screen-seeds", default=3, type=int)
    parser.add_argument("--final-top-configs", default=18, type=int)
    parser.add_argument("--final-seeds", default=8, type=int)
    parser.add_argument("--ensemble-pool-size", default=40, type=int)
    parser.add_argument("--bootstrap-repeats", default=160, type=int)
    parser.add_argument("--resume-postprocess", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.run_name:
        return (args.output_dir / args.run_name).resolve()
    if args.smoke:
        return (args.output_dir / "smoke").resolve()
    return args.output_dir.resolve()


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


def integrated_anchor_candidates(screen_configs: int, smoke: bool) -> list[UnifiedCandidate]:
    hidden_candidates = hidden_candidate_grid(max(screen_configs, 35))
    hidden_map = candidate_lookup(hidden_candidates)
    anchors: list[UnifiedCandidate] = [
        UnifiedCandidate(
            "unified_scoremax_te_panelweighted",
            "CatBoost",
            {
                "iterations": 500,
                "depth": 5,
                "learning_rate": 0.015,
                "l2_leaf_reg": 30.0,
                "random_strength": 1.5,
                "bagging_temperature": 1.0,
                "auto_class_weights": "Balanced",
            },
            "score_max_stats",
            "panel_weighted_all_labeled",
            True,
            "top300",
        )
    ]
    for name in [
        "hidden_proxy_guard_scoremax_d5_l236",
        "hidden_anchor_scoremax_balanced_d5",
        "hidden_random_17_friend_pairs_plus_ours_panel_weighted_all_labeled_d4",
        "hidden_random_16_score_max_stats_panel_weighted_all_labeled_d4",
        "hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5",
    ]:
        if name in hidden_map:
            anchors.append(hidden_map[name])
    return anchors[:2] if smoke else anchors


def integrated_screen_candidates(screen_configs: int, smoke: bool) -> tuple[list[UnifiedCandidate], dict[str, list[str]]]:
    anchors = integrated_anchor_candidates(screen_configs, smoke)
    drop_map: dict[str, list[str]] = {}
    candidates: list[UnifiedCandidate] = []
    for anchor in anchors:
        candidates.append(anchor)
        adv = replace(anchor, name=f"{anchor.name}_advprune_top10")
        candidates.append(adv)
        drop_map[adv.name] = ["__TOP10_SHIFT__"]
        candidates.append(replace(anchor, name=f"{anchor.name}_density_ratio_clip20", training_pool="density_ratio_clip20"))
        candidates.append(replace(anchor, name=f"{anchor.name}_hard_negative_weighted", training_pool="hard_negative_reweighted_all"))
        candidates.append(replace(anchor, name=f"{anchor.name}_precision_guarded", training_pool="official_hardened_all_labeled"))
        candidates.append(replace(anchor, name=f"{anchor.name}_native_nan", feature_recipe=f"{anchor.feature_recipe}__native_nan"))

    candidates.append(
        UnifiedCandidate(
            "integrated_extratrees_friend_pairs",
            "ExtraTrees",
            {"n_estimators": 220 if smoke else 700, "min_samples_leaf": 2},
            "friend_pairs_plus_ours",
            "target_prevalence_weighted_all",
            False,
            "top300",
        )
    )
    if smoke:
        return candidates, drop_map

    used = {candidate.name for candidate in candidates}
    for candidate in hidden_candidate_grid(max(screen_configs, 60)):
        if candidate.name in used:
            continue
        candidates.append(candidate)
        used.add(candidate.name)
        if len(candidates) >= screen_configs:
            break
    return candidates[:screen_configs], drop_map


def apply_native_nan_strategy(
    raw_frames: dict[str, pd.DataFrame],
    frames: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    schema: dict[str, Any],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    native_frames: dict[str, pd.DataFrame] = {}
    categorical = set(categorical_cols)
    fill_values = dict(schema.get("numeric_fill_values", {}))
    for panel, processed in frames.items():
        raw = raw_frames[panel]
        out = processed.copy()
        for col in schema.get("base_feature_columns", []):
            if col == "Panel" or col not in features or col in categorical or col not in raw.columns:
                continue
            out[col] = pd.to_numeric(raw[col], errors="coerce").astype(float)
            fill_values[col] = None
        native_frames[panel] = out
    native_schema = dict(schema)
    native_schema["numeric_fill_values"] = fill_values
    native_schema["missing_strategy"] = f"{schema.get('missing_strategy', 'unified_group_fill')}_native_nan"
    native_schema["native_nan_numeric"] = True
    return native_frames, native_schema


def add_density_ratio_clip_pool(
    frames: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    pools: dict[str, pd.DataFrame],
    smoke: bool,
) -> dict[str, pd.DataFrame]:
    output = dict(pools)
    pool = output["all_labeled_dedup"].copy()
    if pool.empty:
        output["density_ratio_clip20"] = pool
        return output

    cat_indices = [features.index(col) for col in categorical_cols if col in features]
    master = frames["MASTER"].copy()
    master_ids = set(master[ID_COL].astype(str))
    weights = np.ones(len(pool), dtype=float)
    for panel in PANEL_NAMES:
        panel_df = frames[panel][~frames[panel][ID_COL].astype(str).isin(master_ids)].copy()
        left = master.copy()
        right = panel_df.copy()
        left["__domain"] = 0
        right["__domain"] = 1
        domain_df = pd.concat([left, right], ignore_index=True)
        if domain_df["__domain"].nunique() < 2:
            continue
        if smoke and len(domain_df) > 700:
            domain_df = pd.concat(
                [
                    domain_df[domain_df["__domain"] == 0].sample(
                        min(int((domain_df["__domain"] == 0).sum()), 350),
                        random_state=SEED,
                    ),
                    domain_df[domain_df["__domain"] == 1].sample(
                        min(int((domain_df["__domain"] == 1).sum()), 350),
                        random_state=SEED,
                    ),
                ],
                ignore_index=True,
            )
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
        y = domain_df["__domain"].astype(int)
        model.fit(domain_df[features], y, cat_features=cat_indices)
        prob = model.predict_proba(pool[features])[:, 1]
        ratio = prob / np.clip(1.0 - prob, 1e-4, None)
        ratio = ratio / max(float(np.median(ratio)), 1e-6)
        weights *= np.sqrt(np.clip(ratio, 0.5, 2.0))
    weights = np.clip(weights, 0.5, 2.0)
    weights = weights / max(float(np.mean(weights)), 1e-6)
    pool[SAMPLE_WEIGHT_COL] = weights
    output["density_ratio_clip20"] = pool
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
            pools = build_hidden_training_pools(frames, hard_negative_ids)
            pools = add_density_ratio_clip_pool(frames, features, cats, pools, smoke)
            schema["feature_recipe"] = recipe
            cache[recipe] = (frames, features, cats, pools, schema)
        return cache[recipe]

    return get


def resolve_drop_features(candidate_name: str, shift_features: list[str], drop_map: dict[str, list[str]]) -> list[str]:
    raw = drop_map.get(candidate_name, [])
    if raw == ["__TOP10_SHIFT__"]:
        return shift_features[:10]
    return raw


def run_candidate_evaluations(
    candidates: list[UnifiedCandidate],
    seeds: list[int],
    get_cached: Any,
    importance_order: list[str],
    metrics_dir: Path,
    predictions_dir: Path,
    stage: str,
    shift_features: list[str],
    drop_map: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    total = max(1, len(candidates) * len(seeds))
    counter = 0
    for candidate in candidates:
        frames, features, cats, pools, _schema = get_cached(candidate.feature_recipe)
        dropped = resolve_drop_features(candidate.name, shift_features, drop_map)
        local_features = [feature for feature in features if feature not in set(dropped)]
        local_cats = [col for col in cats if col in local_features]
        for seed in seeds:
            counter += 1
            print(f"[{stage} {counter}/{total}] {candidate.name} seed={seed}", flush=True)
            r, p = evaluate_candidate_seed(
                candidate,
                seed,
                stage,
                frames,
                pools,
                local_features,
                local_cats,
                importance_order,
            )
            for row in r:
                row["dropped_features"] = "|".join(dropped)
                row["native_nan"] = candidate.feature_recipe.endswith("__native_nan")
            rows.extend(r)
            predictions.extend(p)
            pd.DataFrame(rows).to_csv(metrics_dir / f"{stage}_metrics_partial.csv", index=False)
    metrics = pd.DataFrame(rows)
    pred_df = pd.DataFrame(predictions)
    metrics.to_csv(metrics_dir / f"{stage}_metrics.csv", index=False)
    pred_df.to_csv(predictions_dir / f"{stage}_prediction_pool.csv", index=False)
    return metrics, pred_df


def integrated_seed_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if results.empty:
        return pd.DataFrame()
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
        if balanced.empty or official.empty or panels.empty:
            continue
        panel_by_name = panels.groupby("dataset")["f1"].mean().to_dict()
        balanced_f1 = float(balanced["f1"].mean())
        official_f1 = float(official["f1"].mean())
        official_mcc = float(official["mcc"].mean())
        official_precision = float(official["precision"].mean())
        official_recall = float(official["recall"].mean())
        official_pr_auc = float(official["pr_auc"].mean())
        panel_mean = float(panels["f1"].mean())
        worst_panel = min(panel_by_name.values()) if panel_by_name else np.nan
        kanser = float(panel_by_name.get("KANSER", np.nan))
        proxy = 0.5 * balanced_f1 + 0.5 * panel_mean
        diagnostic = bool(not np.isnan(kanser) and kanser < TARGET_MIN_KANSER)
        proxy_track = bool(
            proxy > PROXY_ANCHOR
            and kanser >= PROXY_KANSER
            and official_mcc >= PROXY_OFFICIAL_MCC
            and official_precision >= TARGET_MIN_PRECISION
        )
        robust_track = bool(
            official_f1 > ROBUST_OFFICIAL_F1
            and official_mcc > ROBUST_OFFICIAL_MCC
            and kanser >= TARGET_MIN_KANSER
            and proxy >= ROBUST_PROXY
            and official_precision >= TARGET_MIN_PRECISION
        )
        eligible_main = bool(
            not diagnostic
            and proxy >= ROBUST_PROXY
            and official_precision >= TARGET_MIN_PRECISION
            and (official_mcc >= ROBUST_OFFICIAL_MCC or proxy > PROXY_ANCHOR)
        )
        decision = (
            0.35 * proxy
            + 0.25 * official_f1
            + 0.20 * official_mcc
            + 0.15 * (worst_panel if not pd.isna(worst_panel) else 0.0)
            + 0.05 * official_precision
        )
        if diagnostic:
            decision -= 0.08
        if official_precision < TARGET_MIN_PRECISION:
            decision -= 0.02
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
                "stage": group["stage"].iloc[0],
                "balanced_master_f1": balanced_f1,
                "official_like_f1": official_f1,
                "official_like_mcc": official_mcc,
                "official_like_precision": official_precision,
                "official_like_recall": official_recall,
                "official_like_pr_auc": official_pr_auc,
                "panel_no_overlap_default_mean_f1": panel_mean,
                "kanser_f1": kanser,
                "pah_f1": panel_by_name.get("PAH", np.nan),
                "cftr_f1": panel_by_name.get("CFTR", np.nan),
                "worst_panel_f1": worst_panel,
                "leaderboard_proxy": proxy,
                "balanced_decision_score": decision,
                "eligible_main": eligible_main,
                "proxy_track_pass": proxy_track,
                "robust_track_pass": robust_track,
                "diagnostic_only": diagnostic,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["eligible_main", "balanced_decision_score", "proxy_track_pass", "robust_track_pass", "leaderboard_proxy"],
        ascending=False,
    ).reset_index(drop=True)


def integrated_candidate_summary(seed_summary: pd.DataFrame) -> pd.DataFrame:
    if seed_summary.empty:
        return pd.DataFrame()
    metric_cols = [
        "balanced_master_f1",
        "official_like_f1",
        "official_like_mcc",
        "official_like_precision",
        "official_like_recall",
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
        seed_summary.groupby(
            ["candidate", "model_type", "feature_recipe", "training_pool", "feature_subset", "use_target_encoding"],
            dropna=False,
        )[metric_cols]
        .mean()
        .reset_index()
        .sort_values(["balanced_decision_score", "leaderboard_proxy"], ascending=False)
    )


def evaluation_rows_for_scores(
    candidate: UnifiedCandidate,
    model_id: str,
    dataset: str,
    split_name: str,
    y_true: pd.Series | np.ndarray,
    score: np.ndarray,
    seed: int | str,
    stage: str,
    train_rows: int,
) -> list[dict[str, Any]]:
    f1_threshold, _ = best_threshold(y_true, score, "f1")
    mcc_threshold, _ = best_threshold(y_true, score, "mcc")
    rows = []
    for mode, threshold in [("default_0_5", 0.5), ("f1_tuned", f1_threshold), ("mcc_tuned", mcc_threshold)]:
        pred = labels_at_threshold(score, threshold)
        y = np.asarray(y_true, dtype=int)
        rows.append(
            {
                "candidate": candidate.name,
                MODEL_ID_COL: model_id,
                "model_type": candidate.model_type,
                "feature_recipe": candidate.feature_recipe,
                "training_pool": candidate.training_pool,
                "feature_subset": candidate.feature_subset,
                "use_target_encoding": candidate.use_target_encoding,
                "dataset": dataset,
                "split_name": split_name,
                "threshold_mode": mode,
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
        )
    return rows


def ensemble_metrics_by_model_ids(
    predictions: pd.DataFrame,
    model_ids: list[str],
    candidate_name: str,
    mode: str,
) -> list[dict[str, Any]]:
    subset = predictions[predictions[MODEL_ID_COL].isin(model_ids)].copy()
    if subset.empty:
        return []
    if mode == "rank_average":
        subset["ensemble_score"] = subset.groupby([MODEL_ID_COL, "dataset", "split_name"])["score"].rank(method="average", pct=True)
    else:
        subset["ensemble_score"] = subset["score"]
    grouped = (
        subset.groupby(["dataset", "split_name", ID_COL, "label"], dropna=False)
        .agg(score=("ensemble_score", "mean"), count=("ensemble_score", "count"))
        .reset_index()
    )
    grouped = grouped[grouped["count"] >= min(2, len(model_ids))]
    fake = UnifiedCandidate(candidate_name, "IntegratedEnsemble", {}, mode, "mixed", False)
    rows: list[dict[str, Any]] = []
    for (dataset, split_name), group in grouped.groupby(["dataset", "split_name"], dropna=False):
        rows.extend(
            evaluation_rows_for_scores(
                fake,
                f"{candidate_name}__aggregate",
                str(dataset),
                str(split_name),
                group["label"].astype(int),
                group["score"].to_numpy(float),
                "aggregate",
                "ensemble",
                int(group["count"].sum()),
            )
        )
    return rows


def run_ridge_stacking_oof(predictions: pd.DataFrame, candidates: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    train_source = predictions[
        (predictions["candidate"].isin(candidates))
        & (predictions["dataset"] == "MASTER")
        & (predictions["split_name"] == "balanced_like_train")
    ].copy()
    if train_source.empty or len(candidates) < 2:
        return pd.DataFrame()
    train_source["stack_key"] = train_source["seed"].astype(str) + ":" + train_source[ID_COL].astype(str)
    train_pivot = train_source.pivot_table(index="stack_key", columns="candidate", values="score", aggfunc="mean")
    train_labels = train_source.groupby("stack_key")["label"].first().astype(int).loc[train_pivot.index]
    for dataset, split in [("MASTER", "official_like_master"), *[(panel, "panel_no_overlap") for panel in PANEL_NAMES]]:
        eval_source = predictions[
            (predictions["candidate"].isin(candidates))
            & (predictions["dataset"] == dataset)
            & (predictions["split_name"] == split)
        ].copy()
        if eval_source.empty:
            continue
        eval_source["stack_key"] = eval_source["seed"].astype(str) + ":" + eval_source[ID_COL].astype(str)
        eval_ids = set(eval_source[ID_COL].astype(str))
        local_train = train_source[~train_source[ID_COL].astype(str).isin(eval_ids)].copy()
        if local_train.empty:
            continue
        local_train["stack_key"] = local_train["seed"].astype(str) + ":" + local_train[ID_COL].astype(str)
        x_train = local_train.pivot_table(index="stack_key", columns="candidate", values="score", aggfunc="mean")
        y_train = local_train.groupby("stack_key")["label"].first().astype(int).loc[x_train.index]
        x_eval = eval_source.pivot_table(index="stack_key", columns="candidate", values="score", aggfunc="mean")
        y_eval = eval_source.groupby("stack_key")["label"].first().astype(int).loc[x_eval.index]
        usable = [col for col in train_pivot.columns if col in x_train.columns and col in x_eval.columns]
        if len(usable) < 2 or y_train.nunique() < 2:
            continue
        means = x_train[usable].mean()
        xtr = x_train[usable].fillna(means)
        xev = x_eval[usable].fillna(means)
        ridge = Ridge(alpha=1.0, random_state=SEED)
        ridge.fit(xtr, y_train)
        score = np.clip(ridge.predict(xev), 0.0, 1.0)
        fake = UnifiedCandidate("integrated_ridge_stacking", "OOFRidgeStacking", {}, "stacking", "prediction_pool", False)
        rows.extend(
            evaluation_rows_for_scores(
                fake,
                f"integrated_ridge_stacking__{dataset}_{split}",
                dataset,
                split,
                y_eval,
                score,
                "stack",
                "stacking",
                len(xtr),
            )
        )
    return pd.DataFrame(rows)


def threshold_grid_metrics(y_true: np.ndarray, score: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    pred = s[:, None] >= thresholds[None, :]
    pos = y[:, None] == 1
    neg = ~pos
    tp = (pred & pos).sum(axis=0).astype(float)
    fp = (pred & neg).sum(axis=0).astype(float)
    fn = ((~pred) & pos).sum(axis=0).astype(float)
    tn = ((~pred) & neg).sum(axis=0).astype(float)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denom, out=np.zeros_like(tp), where=denom > 0)
    return pd.DataFrame(
        {
            "threshold": thresholds.astype(float),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mcc": mcc,
        }
    )


def select_threshold(metric_grid: pd.DataFrame, mode: str) -> pd.Series:
    if metric_grid.empty:
        return pd.Series({"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mcc": 0.0})
    if mode == "f1_bootstrap":
        return metric_grid.sort_values(["f1", "mcc", "precision"], ascending=False).iloc[0]
    if mode == "mcc_bootstrap":
        return metric_grid.sort_values(["mcc", "f1", "precision"], ascending=False).iloc[0]
    eligible = metric_grid[metric_grid["precision"] >= TARGET_MIN_PRECISION]
    if eligible.empty:
        eligible = metric_grid
    return eligible.sort_values(["f1", "mcc", "precision"], ascending=False).iloc[0]


def run_threshold_bootstrap_fast(
    predictions: pd.DataFrame,
    candidates: list[str],
    repeats: int,
    smoke: bool,
) -> pd.DataFrame:
    target = predictions[
        (predictions["candidate"].isin(candidates))
        & (predictions["dataset"] == "MASTER")
        & (predictions["split_name"] == "official_like_master")
    ].copy()
    if target.empty:
        return pd.DataFrame()
    repeats = min(repeats, 25) if smoke else repeats
    thresholds = np.asarray(list(THRESHOLD_GRID), dtype=float)
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, Any]] = []
    for (candidate, model_id, seed), group in target.groupby(["candidate", MODEL_ID_COL, "seed"], dropna=False):
        y = group["label"].astype(int).to_numpy()
        score = group["score"].to_numpy(float)
        if len(y) == 0 or len(np.unique(y)) < 2:
            continue
        for rep in range(repeats):
            idx = rng.integers(0, len(y), size=len(y))
            yy = y[idx]
            ss = score[idx]
            if len(np.unique(yy)) < 2:
                continue
            grid = threshold_grid_metrics(yy, ss, thresholds)
            for mode in ["f1_bootstrap", "mcc_bootstrap", "precision_floor"]:
                selected = select_threshold(grid, mode)
                rows.append(
                    {
                        "candidate": candidate,
                        MODEL_ID_COL: model_id,
                        "seed": seed,
                        "replicate": rep,
                        "threshold_mode": mode,
                        "threshold": float(selected["threshold"]),
                        "precision": float(selected["precision"]),
                        "recall": float(selected["recall"]),
                        "f1": float(selected["f1"]),
                        "mcc": float(selected["mcc"]),
                        "precision_floor_met": bool(mode != "precision_floor" or selected["precision"] >= TARGET_MIN_PRECISION),
                    }
                )
    return pd.DataFrame(rows)


def precision_guard_thresholds_fast(predictions: pd.DataFrame, min_precision: float = TARGET_MIN_PRECISION) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    thresholds = np.asarray(list(THRESHOLD_GRID), dtype=float)
    rows: list[dict[str, Any]] = []
    for keys, group in predictions.groupby(["candidate", MODEL_ID_COL, "dataset", "split_name", "seed", "stage"], dropna=False):
        candidate, model_id, dataset, split_name, seed, stage = keys
        y = group["label"].astype(int).to_numpy()
        score = group["score"].to_numpy(float)
        if len(y) == 0:
            continue
        grid = threshold_grid_metrics(y, score, thresholds)
        eligible = grid[grid["precision"] >= min_precision]
        if eligible.empty:
            continue
        best = eligible.sort_values(["f1", "mcc", "precision"], ascending=False).iloc[0]
        rows.append(
            {
                "candidate": candidate,
                MODEL_ID_COL: model_id,
                "dataset": dataset,
                "split_name": split_name,
                "seed": seed,
                "stage": stage,
                "threshold": float(best["threshold"]),
                "precision": float(best["precision"]),
                "recall": float(best["recall"]),
                "f1": float(best["f1"]),
                "mcc": float(best["mcc"]),
            }
        )
    return pd.DataFrame(rows)


def integrated_threshold_policy(results: pd.DataFrame, candidate: str) -> dict[str, Any]:
    def median(split: str, mode: str, fallback: float) -> float:
        subset = results[
            (results["candidate"] == candidate)
            & (results["dataset"] == "MASTER")
            & (results["split_name"] == split)
            & (results["threshold_mode"] == mode)
        ]
        if subset.empty:
            return fallback
        return float(subset["threshold"].median())

    global_threshold = median("official_like_master", "f1_tuned", 0.5)
    mcc_threshold = median("official_like_master", "mcc_tuned", global_threshold)
    panel_thresholds = {"MASTER": global_threshold}
    for panel in PANEL_NAMES:
        panel_thresholds[panel] = global_threshold
    return {
        "primary_threshold": 0.5,
        "global_threshold": global_threshold,
        "mcc_threshold": mcc_threshold,
        "panel_thresholds": panel_thresholds,
        "threshold_sources": {
            "global_threshold": "integrated tactical official_like_master f1_tuned median",
            "mcc_threshold": "integrated tactical official_like_master mcc_tuned median",
            "panel_thresholds": "not promoted; global threshold reused for panels",
        },
    }


def export_integrated_catboost_model(
    candidate: UnifiedCandidate,
    seed: int,
    dropped_features: list[str],
    get_cached: Any,
    importance_order: list[str],
    output_dir: Path,
    model_name: str,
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
    out_schema["integrated_dropped_features"] = dropped_features
    write_json(schema_path, out_schema)
    return {
        "candidate": candidate.name,
        "seed": int(seed),
        "model_id": f"{candidate.name}__seed{seed}",
        "model_path": str(model_path.relative_to(output_dir)),
        "schema_path": str(schema_path.relative_to(output_dir)),
    }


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
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def write_summary(output_dir: Path, seed_summary: pd.DataFrame, candidate_summary: pd.DataFrame, exports: dict[str, Any]) -> None:
    best = seed_summary.iloc[0] if not seed_summary.empty else pd.Series(dtype=object)
    best_proxy = seed_summary.loc[seed_summary["leaderboard_proxy"].idxmax()] if not seed_summary.empty else pd.Series(dtype=object)
    best_official = seed_summary.loc[seed_summary["official_like_f1"].idxmax()] if not seed_summary.empty else pd.Series(dtype=object)
    lines = [
        "# Integrated Tactical Night Run Summary",
        "",
        "Bu klasor teslim raporu degil; raporlardan cikan mantikli taktiklerin skor deneyidir.",
        "",
        "## Best Balanced Row",
        "",
    ]
    if not best.empty:
        lines.extend(
            [
                f"- Candidate: `{best['candidate']}` seed `{best['seed']}`.",
                f"- Decision score: `{best['balanced_decision_score']:.4f}`.",
                f"- Proxy: `{best['leaderboard_proxy']:.4f}`.",
                f"- Official-like F1/MCC/Precision: `{best['official_like_f1']:.4f}` / `{best['official_like_mcc']:.4f}` / `{best['official_like_precision']:.4f}`.",
                f"- KANSER/PAH/CFTR: `{best['kanser_f1']:.4f}` / `{best['pah_f1']:.4f}` / `{best['cftr_f1']:.4f}`.",
                f"- Proxy pass / robust pass / eligible: `{best['proxy_track_pass']}` / `{best['robust_track_pass']}` / `{best['eligible_main']}`.",
            ]
        )
    lines.extend(["", "## Best Proxy And Official-Like", ""])
    if not best_proxy.empty:
        lines.append(
            f"- Best proxy: `{best_proxy['candidate']}` seed `{best_proxy['seed']}`, proxy `{best_proxy['leaderboard_proxy']:.4f}`, KANSER `{best_proxy['kanser_f1']:.4f}`."
        )
    if not best_official.empty:
        lines.append(
            f"- Best official-like: `{best_official['candidate']}` seed `{best_official['seed']}`, official-like `{best_official['official_like_f1']:.4f}/{best_official['official_like_mcc']:.4f}`, KANSER `{best_official['kanser_f1']:.4f}`."
        )
    lines.extend(
        [
            "",
            "## Exported Artifacts",
            "",
            f"- Best single: `{exports.get('best_single', {}).get('model_path', 'n/a')}`.",
            f"- Ensemble manifest: `{exports.get('ensemble_manifest', 'n/a')}`.",
            "",
            "## Top Candidate Summary",
            "",
        ]
    )
    if not candidate_summary.empty:
        display = candidate_summary.head(10)[
            [
                "candidate",
                "leaderboard_proxy",
                "official_like_f1",
                "official_like_mcc",
                "official_like_precision",
                "kanser_f1",
                "balanced_decision_score",
            ]
        ]
        lines.extend(simple_markdown_table(display))
    (output_dir / "reports" / "integrated_tactical_night_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.screen_configs = min(args.screen_configs, 10)
        args.screen_seeds = 1
        args.final_top_configs = min(args.final_top_configs, 4)
        args.final_seeds = 1
        args.ensemble_pool_size = min(args.ensemble_pool_size, 4)
        args.bootstrap_repeats = min(args.bootstrap_repeats, 25)

    output_dir = resolve_output_dir(args)
    dirs = ensure_dirs(output_dir)
    source_tactic_matrix().to_csv(dirs["metrics"] / "source_tactic_matrix.csv", index=False)
    optional_dependency_status().to_csv(dirs["metrics"] / "optional_dependency_status.csv", index=False)

    data_root = args.data_root.resolve()
    raw_frames = read_inputs(discover_input_files(data_root))
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)
    importance_order = load_importance_order(data_root / "outputs/metrics/master_feature_importance.csv")
    hard_negative_ids = read_hard_negative_ids(data_root)
    (dirs["metrics"] / "hard_negative_pool.txt").write_text(
        "\n".join(sorted(hard_negative_ids)) + "\n",
        encoding="utf-8",
    )

    get_cached = feature_cache_builder(
        raw_frames,
        base_features,
        categorical_cols,
        indicator_cols,
        hard_negative_ids,
        args.smoke,
    )
    score_frames, score_features, score_cats, _score_pools, _score_schema = get_cached("score_max_stats")
    adversarial = run_adversarial_validation(score_frames, score_features, score_cats, args.smoke)
    adversarial.to_csv(dirs["metrics"] / "adversarial_shift_audit.csv", index=False)
    shift_features = top_shift_features(adversarial, 50)

    screen_candidates, drop_map = integrated_screen_candidates(args.screen_configs, args.smoke)
    for candidate in screen_candidates:
        if candidate.name.endswith("_advprune_top10"):
            drop_map[candidate.name] = ["__TOP10_SHIFT__"]
    candidate_map = candidate_lookup(screen_candidates)

    screen_seeds = SCREEN_SEEDS[: args.screen_seeds]
    final_seeds = FINAL_SEEDS[: args.final_seeds]
    if args.resume_postprocess:
        screen_metrics = pd.read_csv(dirs["metrics"] / "screen_metrics.csv")
        final_metrics = pd.read_csv(dirs["metrics"] / "final_metrics.csv")
        screen_predictions = pd.read_csv(dirs["predictions"] / "screen_prediction_pool.csv")
        final_predictions = pd.read_csv(dirs["predictions"] / "final_prediction_pool.csv")
        screen_seed_summary = integrated_seed_summary(screen_metrics)
        screen_seed_summary.to_csv(dirs["metrics"] / "screen_seed_summary.csv", index=False)
    else:
        screen_metrics, screen_predictions = run_candidate_evaluations(
            screen_candidates,
            screen_seeds,
            get_cached,
            importance_order,
            dirs["metrics"],
            dirs["predictions"],
            "screen",
            shift_features,
            drop_map,
        )
        screen_seed_summary = integrated_seed_summary(screen_metrics)
        screen_seed_summary.to_csv(dirs["metrics"] / "screen_seed_summary.csv", index=False)

        top_by_decision = top_unique_candidates(
            screen_seed_summary,
            ["eligible_main", "balanced_decision_score", "leaderboard_proxy"],
            args.final_top_configs,
        )
        top_by_proxy = top_unique_candidates(screen_seed_summary, ["leaderboard_proxy", "balanced_decision_score"], args.final_top_configs)
        top_by_official = top_unique_candidates(screen_seed_summary, ["official_like_f1", "official_like_mcc"], args.final_top_configs)
        final_names = list(dict.fromkeys(top_by_decision + top_by_proxy + top_by_official))[: args.final_top_configs]
        final_candidates = [candidate_map[name] for name in final_names if name in candidate_map]

        final_metrics, final_predictions = run_candidate_evaluations(
            final_candidates,
            final_seeds,
            get_cached,
            importance_order,
            dirs["metrics"],
            dirs["predictions"],
            "final",
            shift_features,
            drop_map,
        )

    raw_results = pd.concat([screen_metrics, final_metrics], ignore_index=True)
    raw_predictions = pd.concat([screen_predictions, final_predictions], ignore_index=True)
    raw_results.to_csv(dirs["metrics"] / "all_metrics_raw.csv", index=False)
    raw_predictions.to_csv(dirs["predictions"] / "validation_prediction_pool_raw.csv", index=False)

    final_keys = ["candidate", "seed", "dataset", "split_name", "threshold_mode"]
    prediction_keys = ["candidate", "seed", "row_key"]
    raw_results["__stage_rank"] = raw_results["stage"].map({"screen": 0, "final": 1}).fillna(0).astype(int)
    model_results = (
        raw_results.sort_values("__stage_rank")
        .drop_duplicates(final_keys, keep="last")
        .drop(columns=["__stage_rank"])
        .reset_index(drop=True)
    )
    raw_predictions["__stage_rank"] = raw_predictions["stage"].map({"screen": 0, "final": 1}).fillna(0).astype(int)
    predictions = (
        raw_predictions.sort_values("__stage_rank")
        .drop_duplicates(prediction_keys, keep="last")
        .drop(columns=["__stage_rank"])
        .reset_index(drop=True)
    )

    seed_summary = integrated_seed_summary(model_results)
    selected_for_export = correlation_pruned_model_ids(predictions, seed_summary, args.ensemble_pool_size)
    selected_for_export.to_csv(dirs["metrics"] / "correlation_pruned_ensemble_selection.csv", index=False)
    if selected_for_export.empty:
        selected_for_export = seed_summary[seed_summary["model_type"] == "CatBoost"].head(args.ensemble_pool_size).copy()

    selected_model_ids = selected_for_export[MODEL_ID_COL].dropna().astype(str).head(args.ensemble_pool_size).tolist()
    ensemble_rows: list[dict[str, Any]] = []
    if selected_model_ids:
        ensemble_rows.extend(
            ensemble_metrics_by_model_ids(
                predictions,
                selected_model_ids,
                "integrated_correlation_pruned_probability_ensemble",
                "probability_average",
            )
        )
        ensemble_rows.extend(
            ensemble_metrics_by_model_ids(
                predictions,
                selected_model_ids,
                "integrated_correlation_pruned_rank_ensemble",
                "rank_average",
            )
        )

    top_stack_candidates = (
        seed_summary[seed_summary["model_type"].isin(["CatBoost", "ExtraTrees"])]
        .drop_duplicates("candidate")
        .head(8)["candidate"]
        .astype(str)
        .tolist()
    )
    stacking = run_stacking_oof(predictions, top_stack_candidates)
    ridge_stacking = run_ridge_stacking_oof(predictions, top_stack_candidates)
    stacking_ensemble = pd.concat([pd.DataFrame(ensemble_rows), stacking, ridge_stacking], ignore_index=True)
    stacking_ensemble.to_csv(dirs["metrics"] / "stacking_ensemble_metrics.csv", index=False)

    posthoc_candidates = (
        seed_summary[seed_summary["model_type"] == "CatBoost"]
        .drop_duplicates("candidate")
        .head(8)["candidate"]
        .astype(str)
        .tolist()
    )
    calibration_path = dirs["metrics"] / "calibration_ablation.csv"
    if args.resume_postprocess and calibration_path.exists():
        calibration = pd.read_csv(calibration_path)
    else:
        calibration = run_calibration_ablation(predictions, posthoc_candidates)
        calibration.to_csv(calibration_path, index=False)

    threshold_path = dirs["metrics"] / "threshold_bootstrap.csv"
    if args.resume_postprocess and threshold_path.exists():
        threshold_bootstrap = pd.read_csv(threshold_path)
    else:
        threshold_bootstrap = run_threshold_bootstrap_fast(predictions, posthoc_candidates, args.bootstrap_repeats, args.smoke)
        threshold_bootstrap.to_csv(threshold_path, index=False)

    precision_path = dirs["metrics"] / "precision_guard_thresholds.csv"
    if args.resume_postprocess and precision_path.exists():
        precision_guard = pd.read_csv(precision_path)
    else:
        precision_guard = precision_guard_thresholds_fast(predictions, TARGET_MIN_PRECISION)
        precision_guard.to_csv(precision_path, index=False)

    analysis_results = pd.concat([model_results, stacking_ensemble, calibration], ignore_index=True)
    analysis_results.to_csv(dirs["metrics"] / "all_metrics.csv", index=False)
    final_decision = integrated_seed_summary(analysis_results)
    final_decision.to_csv(dirs["metrics"] / "final_decision_table.csv", index=False)
    candidate_summary = integrated_candidate_summary(final_decision)
    candidate_summary.to_csv(dirs["metrics"] / "integrated_candidate_summary.csv", index=False)

    exportable_single = final_decision[
        (final_decision["model_type"] == "CatBoost")
        & (~final_decision["diagnostic_only"])
    ].copy()
    if exportable_single.empty:
        exportable_single = final_decision[final_decision["model_type"] == "CatBoost"].copy()
    best_single_row = exportable_single.iloc[0]
    best_single_candidate = candidate_map[str(best_single_row["candidate"])]
    best_single_drop = resolve_drop_features(best_single_candidate.name, shift_features, drop_map)
    best_single_export = export_integrated_catboost_model(
        best_single_candidate,
        int(best_single_row["seed"]),
        best_single_drop,
        get_cached,
        importance_order,
        output_dir,
        "best_integrated_single",
    )
    single_policy = integrated_threshold_policy(analysis_results, best_single_candidate.name)
    write_json(dirs["metrics"] / "best_integrated_threshold_policy.json", single_policy)

    member_exports: list[dict[str, Any]] = []
    for idx, row in enumerate(selected_for_export.head(args.ensemble_pool_size).to_dict("records")):
        candidate_name = str(row["candidate"])
        if candidate_name not in candidate_map:
            continue
        candidate = candidate_map[candidate_name]
        seed = int(row["seed"])
        dropped = resolve_drop_features(candidate.name, shift_features, drop_map)
        export = export_integrated_catboost_model(
            candidate,
            seed,
            dropped,
            get_cached,
            importance_order,
            output_dir,
            f"ensemble_model_{idx}_{sanitize_name(candidate.name)}_seed{seed}",
        )
        export["weight"] = 1.0
        export["selection_rank"] = idx + 1
        member_exports.append(export)

    panel_ensembles: dict[str, Any] = {}
    for panel in PANEL_NAMES:
        panel_col = f"{panel.lower()}_f1"
        panel_rank = selected_for_export.sort_values(
            [panel_col if panel_col in selected_for_export.columns else "balanced_decision_score"],
            ascending=False,
        )
        panel_members = []
        for row in panel_rank.head(6).to_dict("records"):
            for member in member_exports:
                if member["candidate"] == row["candidate"] and int(member["seed"]) == int(row["seed"]):
                    panel_members.append(member)
                    break
        panel_ensembles[panel] = {"mode": "average", "members": panel_members or member_exports[:6]}

    ensemble_policy = integrated_threshold_policy(
        analysis_results,
        "integrated_correlation_pruned_probability_ensemble"
        if not stacking_ensemble.empty
        else best_single_candidate.name,
    )
    ensemble_manifest = {
        "base_dir": str(output_dir),
        "selection_summary": {
            "best_single": best_single_export,
            "member_count": len(member_exports),
            "policy": "balanced integrated tactical score with global threshold; panel thresholds not promoted",
        },
        "global_ensemble": {"mode": "average", "members": member_exports},
        "panel_ensembles": panel_ensembles,
        "threshold_policy": ensemble_policy,
    }
    write_json(dirs["manifests"] / "best_integrated_ensemble.json", ensemble_manifest)
    leakage_schema_check(dirs["schemas"]).to_csv(dirs["metrics"] / "leakage_schema_check.csv", index=False)

    exports = {
        "best_single": best_single_export,
        "ensemble_manifest": "manifests/best_integrated_ensemble.json",
    }
    write_json(dirs["metrics"] / "selection_manifest.json", exports)
    write_summary(output_dir, final_decision, candidate_summary, exports)

    print(f"Integrated tactical night run written to {output_dir}")
    if not final_decision.empty:
        best = final_decision.iloc[0]
        print(
            "Best integrated row: "
            f"{best['candidate']} seed={best['seed']} proxy={best['leaderboard_proxy']:.4f} "
            f"official={best['official_like_f1']:.4f}/{best['official_like_mcc']:.4f} "
            f"KANSER={best['kanser_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
