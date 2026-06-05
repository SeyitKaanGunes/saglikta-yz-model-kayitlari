from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from perfection_experiments import labels_at_threshold, safe_auc, write_json
from score_lift_experiments import PANEL_NAMES
from score_maximization_experiments import ID_COL, MODEL_ID_COL, SAMPLE_WEIGHT_COL, TARGET_COL, load_importance_order
from teknofest_report_pipeline import (
    SEED,
    discover_input_files,
    feature_columns,
    infer_categorical_columns,
    infer_missing_indicator_columns,
    read_inputs,
)
from unified_score_boost_experiments import (
    BASELINE_KANSER_F1,
    BASELINE_OFFICIAL_F1,
    BASELINE_OFFICIAL_MCC,
    BASELINE_PROXY,
    HARD_NEGATIVE_OFFICIAL_F1,
    HARD_NEGATIVE_OFFICIAL_MCC,
    PANELS,
    TARGET_COUNTS,
    UnifiedCandidate,
    build_feature_frames,
    build_training_pools,
    candidate_lookup,
    ensemble_metrics,
    evaluate_candidate_seed,
    export_catboost_model,
    fit_catboost,
    optional_dependency_status,
    prefer_final_stage,
    prepare_training,
    target_prevalence,
    threshold_policy,
    top_rate_diagnostic,
    top_unique_candidates,
)


UNIFIED_BALANCED_PROXY = 0.8599460777678599
UNIFIED_BALANCED_OFFICIAL_F1 = 0.600896860986547
UNIFIED_BALANCED_OFFICIAL_MCC = 0.5408913105073041
UNIFIED_BALANCED_KANSER_F1 = 0.8108108108108109
TARGET_OFFICIAL_F1 = 0.6000
TARGET_OFFICIAL_MCC = 0.5350
TARGET_MIN_KANSER = 0.8000
TARGET_MIN_PRECISION = 0.50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hidden-test balanced score strategy experiments.")
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/hidden_test_strategy"), type=Path)
    parser.add_argument("--screen-configs", default=40, type=int)
    parser.add_argument("--screen-seeds", default=4, type=int)
    parser.add_argument("--final-top-configs", default=12, type=int)
    parser.add_argument("--final-seeds", default=8, type=int)
    parser.add_argument("--ensemble-pool-size", default=9, type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:140]


def read_hard_negative_ids(root: Path) -> set[str]:
    path = root / "outputs/unified_score_lab/experiments/night_run_final/predictions/validation_prediction_pool.csv"
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if not {ID_COL, "label", "score", "candidate"}.issubset(df.columns):
        return set()
    focus = df[df["candidate"].isin(["unified_scoremax_te_panelweighted", "random_unified_21_panel_feature_plus_te_all_labeled_dedup_d4"])]
    negatives = focus[pd.to_numeric(focus["label"], errors="coerce") == 0].copy()
    if negatives.empty:
        return set()
    grouped = negatives.groupby(ID_COL)["score"].mean()
    cutoff = max(0.50, float(grouped.quantile(0.85)))
    return set(grouped[grouped >= cutoff].index.astype(str))


def weighted_pool(
    df: pd.DataFrame,
    panel_weights: dict[str, float] | None = None,
    label_weights: dict[int, float] | None = None,
    hard_negative_ids: set[str] | None = None,
    hard_negative_weight: float = 1.0,
) -> pd.DataFrame:
    out = df.copy()
    weights = out.get(SAMPLE_WEIGHT_COL, pd.Series(np.ones(len(out)), index=out.index)).astype(float).to_numpy(copy=True)
    if panel_weights:
        panels = out["__panel"].astype(str).to_numpy()
        for panel, weight in panel_weights.items():
            weights *= np.where(panels == panel, float(weight), 1.0)
    if label_weights:
        labels = pd.to_numeric(out[TARGET_COL], errors="coerce").fillna(0).astype(int).to_numpy()
        for label, weight in label_weights.items():
            weights *= np.where(labels == int(label), float(weight), 1.0)
    if hard_negative_ids:
        ids = out[ID_COL].astype(str).isin(hard_negative_ids).to_numpy()
        labels = pd.to_numeric(out[TARGET_COL], errors="coerce").fillna(0).astype(int).to_numpy()
        weights *= np.where(ids & (labels == 0), float(hard_negative_weight), 1.0)
    out[SAMPLE_WEIGHT_COL] = weights
    return out


def build_hidden_training_pools(frames: dict[str, pd.DataFrame], hard_negative_ids: set[str]) -> dict[str, pd.DataFrame]:
    pools = build_training_pools(frames)
    all_labeled = pools["all_labeled_dedup"]
    panel_weighted = pools["panel_weighted_all_labeled"]
    target_weighted = pools["target_prevalence_weighted_all"]
    pools["kanser_guarded_all_labeled"] = weighted_pool(
        all_labeled,
        panel_weights={"KANSER": 2.40, "PAH": 1.35, "CFTR": 1.35},
        label_weights={1: 1.05},
    )
    pools["kanser_guarded_panel_weighted"] = weighted_pool(
        panel_weighted,
        panel_weights={"KANSER": 1.80, "PAH": 1.20, "CFTR": 1.20},
    )
    pools["official_hardened_all_labeled"] = weighted_pool(
        all_labeled,
        panel_weights={"KANSER": 1.70, "PAH": 1.20, "CFTR": 1.20},
        label_weights={0: 1.35, 1: 0.95},
    )
    pools["hard_negative_reweighted_all"] = weighted_pool(
        target_weighted,
        panel_weights={"KANSER": 1.55},
        hard_negative_ids=hard_negative_ids,
        hard_negative_weight=2.75,
    )
    pools["hidden_balanced_all"] = weighted_pool(
        all_labeled,
        panel_weights={"KANSER": 2.00, "PAH": 1.30, "CFTR": 1.30},
        label_weights={0: 1.15, 1: 1.00},
        hard_negative_ids=hard_negative_ids,
        hard_negative_weight=1.90,
    )
    return pools


def hidden_candidate_grid(limit: int) -> list[UnifiedCandidate]:
    candidates: list[UnifiedCandidate] = [
        UnifiedCandidate(
            "hidden_anchor_scoremax_balanced_d5",
            "CatBoost",
            {"iterations": 650, "depth": 5, "learning_rate": 0.015, "l2_leaf_reg": 30.0, "random_strength": 1.5, "bagging_temperature": 1.0, "auto_class_weights": "Balanced"},
            "score_max_stats",
            "panel_weighted_all_labeled",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "hidden_proxy_guard_scoremax_d4_l224",
            "CatBoost",
            {"iterations": 700, "depth": 4, "learning_rate": 0.025, "l2_leaf_reg": 24.0, "random_strength": 1.5, "bagging_temperature": 0.5, "auto_class_weights": "Balanced"},
            "score_max_stats",
            "kanser_guarded_panel_weighted",
            True,
            "top300",
        ),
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
            "hidden_panel_feature_proxy_d4",
            "CatBoost",
            {"iterations": 650, "depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 16.0, "random_strength": 1.5, "bagging_temperature": 0.5},
            "panel_feature_plus_te",
            "all_labeled_dedup",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "hidden_panel_feature_kanser_guard_d4",
            "CatBoost",
            {"iterations": 650, "depth": 4, "learning_rate": 0.025, "l2_leaf_reg": 24.0, "random_strength": 1.5, "bagging_temperature": 0.5, "auto_class_weights": "SqrtBalanced"},
            "panel_feature_plus_te",
            "kanser_guarded_all_labeled",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "hidden_official_hardened_scoremax_d4",
            "CatBoost",
            {"iterations": 650, "depth": 4, "learning_rate": 0.025, "l2_leaf_reg": 28.0, "random_strength": 3.0, "bagging_temperature": 1.0},
            "score_max_stats",
            "official_hardened_all_labeled",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "hidden_official_hardened_scoremax_d5",
            "CatBoost",
            {"iterations": 650, "depth": 5, "learning_rate": 0.018, "l2_leaf_reg": 36.0, "random_strength": 3.0, "bagging_temperature": 1.0},
            "score_max_stats",
            "official_hardened_all_labeled",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "hidden_hardneg_scoremax_d4",
            "CatBoost",
            {"iterations": 650, "depth": 4, "learning_rate": 0.025, "l2_leaf_reg": 30.0, "random_strength": 3.0, "bagging_temperature": 0.5},
            "score_max_stats",
            "hard_negative_reweighted_all",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "hidden_hardneg_drop90_d4",
            "CatBoost",
            {"iterations": 650, "depth": 4, "learning_rate": 0.035, "l2_leaf_reg": 18.0, "random_strength": 1.5, "bagging_temperature": 0.5},
            "friend_panel_drop90",
            "hard_negative_reweighted_all",
            False,
            "all",
        ),
        UnifiedCandidate(
            "hidden_balanced_friend_pairs_d5",
            "CatBoost",
            {"iterations": 700, "depth": 5, "learning_rate": 0.025, "l2_leaf_reg": 24.0, "random_strength": 1.5, "bagging_temperature": 0.5},
            "friend_pairs_plus_ours",
            "hidden_balanced_all",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "hidden_drop90_flags_kanser_guard_d4",
            "CatBoost",
            {"iterations": 650, "depth": 4, "learning_rate": 0.025, "l2_leaf_reg": 24.0, "random_strength": 1.5, "bagging_temperature": 0.5, "auto_class_weights": "SqrtBalanced"},
            "drop90_with_missing_flags",
            "kanser_guarded_panel_weighted",
            True,
            "top300",
        ),
    ]
    rng = np.random.default_rng(SEED + 911)
    recipes = ["score_max_stats", "panel_feature_plus_te", "friend_pairs_plus_ours", "drop90_with_missing_flags", "friend_panel_drop90"]
    pools = ["panel_weighted_all_labeled", "kanser_guarded_panel_weighted", "kanser_guarded_all_labeled", "official_hardened_all_labeled", "hard_negative_reweighted_all", "hidden_balanced_all"]
    depths = [4, 5]
    while len(candidates) < limit:
        recipe = str(rng.choice(recipes))
        pool = str(rng.choice(pools))
        depth = int(rng.choice(depths))
        use_te = bool(recipe != "friend_panel_drop90" and rng.random() < 0.78)
        params: dict[str, Any] = {
            "iterations": int(rng.choice([550, 650, 800])),
            "depth": depth,
            "learning_rate": float(rng.choice([0.012, 0.015, 0.018, 0.025, 0.035])),
            "l2_leaf_reg": float(rng.choice([12.0, 18.0, 24.0, 30.0, 36.0, 40.0])),
            "random_strength": float(rng.choice([0.5, 1.5, 3.0])),
            "bagging_temperature": float(rng.choice([0.0, 0.5, 1.0, 1.5])),
        }
        if rng.random() < 0.55:
            params["auto_class_weights"] = str(rng.choice(["Balanced", "SqrtBalanced"]))
        candidates.append(
            UnifiedCandidate(
                f"hidden_random_{len(candidates)}_{recipe}_{pool}_d{depth}",
                "CatBoost",
                params,
                recipe,
                pool,
                use_te,
                "top300" if rng.random() < 0.8 else "all",
            )
        )
    return candidates[:limit]


def hidden_objective_summary(results: pd.DataFrame) -> pd.DataFrame:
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
        if balanced.empty or official.empty or panels.empty:
            continue
        panel_by_name = panels.groupby("dataset")["f1"].mean().to_dict()
        balanced_f1 = float(balanced["f1"].mean())
        official_f1 = float(official["f1"].mean())
        official_mcc = float(official["mcc"].mean())
        official_precision = float(official["precision"].mean())
        official_recall = float(official["recall"].mean())
        official_pr = float(official["pr_auc"].mean())
        panel_mean = float(panels["f1"].mean())
        kanser_f1 = float(panel_by_name.get("KANSER", np.nan))
        worst_panel = min(panel_by_name.values()) if panel_by_name else np.nan
        proxy = 0.5 * balanced_f1 + 0.5 * panel_mean
        eligible = (
            kanser_f1 >= TARGET_MIN_KANSER
            and official_mcc >= TARGET_OFFICIAL_MCC
            and official_precision >= TARGET_MIN_PRECISION
            and (official_f1 >= TARGET_OFFICIAL_F1 or (proxy >= BASELINE_PROXY and official_f1 >= BASELINE_OFFICIAL_F1))
        )
        decision = (
            0.31 * proxy
            + 0.23 * official_f1
            + 0.16 * official_mcc
            + 0.13 * (worst_panel if not pd.isna(worst_panel) else 0.0)
            + 0.10 * (kanser_f1 if not pd.isna(kanser_f1) else 0.0)
            + 0.07 * official_precision
        )
        if kanser_f1 < TARGET_MIN_KANSER:
            decision -= 0.07 + min(0.08, (TARGET_MIN_KANSER - kanser_f1) * 0.20)
        if official_mcc < TARGET_OFFICIAL_MCC:
            decision -= 0.035
        if official_f1 < TARGET_OFFICIAL_F1 and proxy < BASELINE_PROXY:
            decision -= 0.025
        if official_precision < TARGET_MIN_PRECISION:
            decision -= 0.025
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
                "official_like_precision": official_precision,
                "official_like_recall": official_recall,
                "official_like_pr_auc": official_pr,
                "panel_no_overlap_default_mean_f1": panel_mean,
                "kanser_f1": panel_by_name.get("KANSER", np.nan),
                "pah_f1": panel_by_name.get("PAH", np.nan),
                "cftr_f1": panel_by_name.get("CFTR", np.nan),
                "worst_panel_f1": worst_panel,
                "leaderboard_proxy": proxy,
                "balanced_decision_score": decision,
                "eligible_main": bool(eligible),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["eligible_main", "balanced_decision_score", "leaderboard_proxy"],
        ascending=False,
    )


def hidden_candidate_summary(seed_summary: pd.DataFrame) -> pd.DataFrame:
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


def rate_controlled_metric_rows(predictions: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    meta = (
        results.drop_duplicates([MODEL_ID_COL])
        .set_index(MODEL_ID_COL)[["model_type", "feature_recipe", "training_pool", "feature_subset", "use_target_encoding"]]
        .to_dict("index")
    )
    rows: list[dict[str, Any]] = []
    for keys, group in predictions.groupby(["candidate", MODEL_ID_COL, "dataset", "split_name", "seed", "stage"], dropna=False):
        candidate, model_id, dataset, split_name, seed, stage = keys
        if dataset not in TARGET_COUNTS:
            continue
        y = group["label"].astype(int)
        score = group["score"].to_numpy(float)
        rate = target_prevalence(str(dataset))
        threshold = float(np.quantile(score, max(0.0, min(1.0, 1.0 - rate))))
        pred = labels_at_threshold(score, threshold)
        m = meta.get(model_id, {})
        rows.append(
            {
                "candidate": candidate,
                MODEL_ID_COL: model_id,
                "model_type": m.get("model_type", ""),
                "feature_recipe": m.get("feature_recipe", ""),
                "training_pool": m.get("training_pool", ""),
                "feature_subset": m.get("feature_subset", ""),
                "use_target_encoding": m.get("use_target_encoding", ""),
                "dataset": dataset,
                "split_name": split_name,
                "threshold_mode": "rate_controlled",
                "threshold": threshold,
                "target_positive_rate": rate,
                "predicted_positive_rate": float(np.mean(pred)),
                "seed": seed,
                "stage": stage,
                "eval_rows": int(len(group)),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "mcc": float(matthews_corrcoef(y, pred)),
                "pr_auc": safe_auc(average_precision_score, y, score),
                "roc_auc": safe_auc(roc_auc_score, y, score),
            }
        )
    return pd.DataFrame(rows)


def precision_guard_thresholds(predictions: pd.DataFrame, min_precision: float = TARGET_MIN_PRECISION) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if predictions.empty:
        return pd.DataFrame()
    thresholds = np.linspace(0.05, 0.95, 181)
    for keys, group in predictions.groupby(["candidate", MODEL_ID_COL, "dataset", "split_name", "seed", "stage"], dropna=False):
        candidate, model_id, dataset, split_name, seed, stage = keys
        y = group["label"].astype(int).to_numpy()
        score = group["score"].to_numpy(float)
        best = None
        for threshold in thresholds:
            pred = labels_at_threshold(score, float(threshold))
            precision = precision_score(y, pred, zero_division=0)
            row = {
                "candidate": candidate,
                MODEL_ID_COL: model_id,
                "dataset": dataset,
                "split_name": split_name,
                "seed": seed,
                "stage": stage,
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "mcc": float(matthews_corrcoef(y, pred)),
            }
            if precision < min_precision:
                continue
            if best is None or (row["f1"], row["mcc"], row["precision"]) > (best["f1"], best["mcc"], best["precision"]):
                best = row
        if best is not None:
            rows.append(best)
    return pd.DataFrame(rows)


def correlation_pruned_model_ids(predictions: pd.DataFrame, seed_summary: pd.DataFrame, pool_size: int) -> pd.DataFrame:
    top = (
        seed_summary[seed_summary["model_type"] == "CatBoost"]
        .drop_duplicates(MODEL_ID_COL)
        .head(max(pool_size * 4, pool_size))
        .copy()
    )
    if top.empty:
        return pd.DataFrame()
    subset = predictions[
        (predictions[MODEL_ID_COL].isin(top[MODEL_ID_COL]))
        & (predictions["dataset"].isin(PANEL_NAMES))
        & (predictions["split_name"] == "panel_no_overlap")
    ].copy()
    subset["panel_row_key"] = subset["dataset"].astype(str) + ":" + subset[ID_COL].astype(str)
    pivot = subset.pivot_table(index="panel_row_key", columns=MODEL_ID_COL, values="score", aggfunc="mean")
    corr = pivot.corr().fillna(0.0) if not pivot.empty else pd.DataFrame()
    selected: list[str] = []
    records: list[dict[str, Any]] = []
    for row in top.to_dict("records"):
        model_id = row[MODEL_ID_COL]
        if not selected:
            max_corr = 0.0
            keep = True
        elif model_id in corr.index:
            max_corr = float(corr.loc[model_id, selected].abs().max())
            keep = max_corr < 0.995
        else:
            max_corr = 0.0
            keep = True
        if keep or len(selected) < max(3, pool_size // 2):
            selected.append(model_id)
            records.append({**row, "selection_rank": len(selected), "max_abs_corr_with_selected": max_corr})
        if len(selected) >= pool_size:
            break
    return pd.DataFrame(records)


def export_hidden_catboost_model(
    candidate: UnifiedCandidate,
    seed: int,
    raw_frames: dict[str, pd.DataFrame],
    base_features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    importance_order: list[str],
    hard_negative_ids: set[str],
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
    pools = build_hidden_training_pools(frames, hard_negative_ids)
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
    schema["training_seed"] = int(seed)
    schema["hard_negative_source"] = "prior_validation_false_positive_pool"
    write_json(schema_path, schema)
    return {
        "candidate": candidate.name,
        "seed": int(seed),
        "model_id": f"{candidate.name}__seed{seed}",
        "model_path": str(model_path.relative_to(output_dir)),
        "schema_path": str(schema_path.relative_to(output_dir)),
    }


def leakage_schema_check(schema_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(schema_dir.glob("*.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        features = set(schema.get("feature_columns", []))
        rows.append(
            {
                "schema": str(path),
                "feature_count": len(features),
                "has_variant_id_feature": ID_COL in features,
                "has_label_feature": TARGET_COL in features,
                "clean": ID_COL not in features and TARGET_COL not in features,
            }
        )
    return pd.DataFrame(rows)


def write_summary(output_dir: Path, seed_summary: pd.DataFrame, candidate_summary: pd.DataFrame, exports: dict[str, Any]) -> None:
    best = seed_summary.iloc[0] if not seed_summary.empty else pd.Series(dtype=object)
    best_proxy = seed_summary.loc[seed_summary["leaderboard_proxy"].idxmax()] if not seed_summary.empty else pd.Series(dtype=object)
    best_official = seed_summary.loc[seed_summary["official_like_f1"].idxmax()] if not seed_summary.empty else pd.Series(dtype=object)
    lines = [
        "# Hidden Test Balanced Strategy Summary",
        "",
        "Hidden test verisi görülmeyeceği için seçim dengeli skor kuralıyla yapıldı.",
        "",
        "## Best Balanced Candidate",
        "",
    ]
    if not best.empty:
        lines.extend(
            [
                f"- Candidate: `{best['candidate']}` seed `{best['seed']}`.",
                f"- Decision score: `{best['balanced_decision_score']:.4f}`.",
                f"- Proxy: `{best['leaderboard_proxy']:.4f}`.",
                f"- Official-like F1/MCC/Precision: `{best['official_like_f1']:.4f}` / `{best['official_like_mcc']:.4f}` / `{best['official_like_precision']:.4f}`.",
                f"- Panel mean/KANSER/Worst: `{best['panel_no_overlap_default_mean_f1']:.4f}` / `{best['kanser_f1']:.4f}` / `{best['worst_panel_f1']:.4f}`.",
                f"- Main eligible: `{bool(best['eligible_main'])}`.",
            ]
        )
    lines.extend(
        [
            "",
            "## Alternative Leaders",
            "",
        ]
    )
    if not best_proxy.empty:
        lines.append(
            f"- Best proxy: `{best_proxy['candidate']}` seed `{best_proxy['seed']}`, proxy `{best_proxy['leaderboard_proxy']:.4f}`, official-like `{best_proxy['official_like_f1']:.4f}/{best_proxy['official_like_mcc']:.4f}`, KANSER `{best_proxy['kanser_f1']:.4f}`."
        )
    if not best_official.empty:
        lines.append(
            f"- Best official-like: `{best_official['candidate']}` seed `{best_official['seed']}`, official-like `{best_official['official_like_f1']:.4f}/{best_official['official_like_mcc']:.4f}`, KANSER `{best_official['kanser_f1']:.4f}`."
        )
    lines.extend(
        [
            "",
            "## Baselines",
            "",
            f"- Previous proxy leader: proxy `{BASELINE_PROXY:.4f}`, official-like `{BASELINE_OFFICIAL_F1:.4f}/{BASELINE_OFFICIAL_MCC:.4f}`, KANSER `{BASELINE_KANSER_F1:.4f}`.",
            f"- Unified balanced: proxy `{UNIFIED_BALANCED_PROXY:.4f}`, official-like `{UNIFIED_BALANCED_OFFICIAL_F1:.4f}/{UNIFIED_BALANCED_OFFICIAL_MCC:.4f}`, KANSER `{UNIFIED_BALANCED_KANSER_F1:.4f}`.",
            f"- Hard-negative official-like anchor: `{HARD_NEGATIVE_OFFICIAL_F1:.4f}/{HARD_NEGATIVE_OFFICIAL_MCC:.4f}`.",
            "",
            "## Exported",
            "",
            f"- Best single: `{exports.get('best_single', {}).get('model_path', 'n/a')}`.",
            f"- Ensemble manifest: `{exports.get('ensemble_manifest', 'n/a')}`.",
            "",
            "## Candidate Mean Top 10",
            "",
        ]
    )
    if not candidate_summary.empty:
        lines.extend(["| candidate | proxy | official F1 | official MCC | KANSER | decision |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for row in candidate_summary.head(10).to_dict("records"):
            lines.append(
                f"| `{row['candidate']}` | {row['leaderboard_proxy']:.4f} | {row['official_like_f1']:.4f} | {row['official_like_mcc']:.4f} | {row['kanser_f1']:.4f} | {row['balanced_decision_score']:.4f} |"
            )
    output_dir.joinpath("hidden_test_strategy_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.screen_configs = min(args.screen_configs, 5)
        args.screen_seeds = min(args.screen_seeds, 2)
        args.final_top_configs = min(args.final_top_configs, 3)
        args.final_seeds = min(args.final_seeds, 2)
        args.ensemble_pool_size = min(args.ensemble_pool_size, 3)

    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    metrics_dir = output_dir / "metrics"
    predictions_dir = output_dir / "predictions"
    for path in [metrics_dir, predictions_dir, output_dir / "models", output_dir / "schemas", output_dir / "reports"]:
        path.mkdir(parents=True, exist_ok=True)

    raw_frames = read_inputs(discover_input_files(data_root))
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)
    importance_order = load_importance_order(data_root / "outputs/metrics/master_feature_importance.csv")
    hard_negative_ids = read_hard_negative_ids(data_root)
    (metrics_dir / "hard_negative_pool.txt").write_text("\n".join(sorted(hard_negative_ids)) + "\n", encoding="utf-8")

    candidates = hidden_candidate_grid(args.screen_configs)
    candidate_map = candidate_lookup(candidates)
    screen_seeds = [7, 19, 42, 2026, 73, 123, 404, 777, 1001, 2027][: args.screen_seeds]
    final_seeds = [7, 19, 42, 2026, 73, 123, 404, 777, 1001, 2027][: args.final_seeds]

    frame_cache: dict[str, tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, pd.DataFrame]]] = {}

    def get_cached(candidate: UnifiedCandidate):
        if candidate.feature_recipe not in frame_cache:
            frames, features, cats, _schema = build_feature_frames(
                raw_frames,
                base_features,
                categorical_cols,
                indicator_cols,
                candidate.feature_recipe,
            )
            frame_cache[candidate.feature_recipe] = (
                frames,
                features,
                cats,
                build_hidden_training_pools(frames, hard_negative_ids),
            )
        return frame_cache[candidate.feature_recipe]

    rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for idx, candidate in enumerate(candidates, start=1):
        print(f"[screen {idx}/{len(candidates)}] {candidate.name}", flush=True)
        frames, features, cats, pools = get_cached(candidate)
        for seed in screen_seeds:
            r, p = evaluate_candidate_seed(candidate, seed, "screen", frames, pools, features, cats, importance_order)
            rows.extend(r)
            prediction_rows.extend(p)
        pd.DataFrame(rows).to_csv(metrics_dir / "all_metrics_partial.csv", index=False)

    screen_results = pd.DataFrame(rows)
    screen_seed_summary = hidden_objective_summary(screen_results)
    screen_seed_summary.to_csv(metrics_dir / "screen_seed_summary.csv", index=False)
    top_by_decision = top_unique_candidates(screen_seed_summary, ["eligible_main", "balanced_decision_score", "leaderboard_proxy"], args.final_top_configs)
    top_by_proxy = top_unique_candidates(screen_seed_summary, ["leaderboard_proxy", "balanced_decision_score"], args.final_top_configs)
    top_by_official = top_unique_candidates(screen_seed_summary, ["official_like_f1", "official_like_mcc"], args.final_top_configs)
    final_names = list(dict.fromkeys(top_by_decision + top_by_proxy + top_by_official))[: args.final_top_configs]
    final_candidates = [candidate_map[name] for name in final_names if name in candidate_map]

    for idx, candidate in enumerate(final_candidates, start=1):
        print(f"[final {idx}/{len(final_candidates)}] {candidate.name}", flush=True)
        frames, features, cats, pools = get_cached(candidate)
        for seed in final_seeds:
            r, p = evaluate_candidate_seed(candidate, seed, "final", frames, pools, features, cats, importance_order)
            rows.extend(r)
            prediction_rows.extend(p)
        pd.DataFrame(rows).to_csv(metrics_dir / "all_metrics_partial.csv", index=False)

    raw_results = pd.DataFrame(rows)
    predictions = pd.DataFrame(prediction_rows)
    final_results = prefer_final_stage(
        raw_results[raw_results["stage"].isin(["screen", "final"])],
        ["candidate", "seed", "dataset", "split_name", "threshold_mode"],
    )
    predictions = prefer_final_stage(predictions, ["candidate", "seed", "row_key"])
    seed_summary = hidden_objective_summary(final_results)

    top_catboost_names = (
        seed_summary[seed_summary["model_type"] == "CatBoost"]
        .head(args.ensemble_pool_size)
        .drop_duplicates("candidate")["candidate"]
        .tolist()
    )
    ensemble_rows: list[dict[str, Any]] = []
    if top_catboost_names:
        ensemble_rows.extend(ensemble_metrics(predictions, top_catboost_names, "hidden_probability_ensemble", "probability_average"))
        ensemble_rows.extend(ensemble_metrics(predictions, top_catboost_names, "hidden_rank_average_ensemble", "rank_average"))
    analysis_results = final_results.copy()
    if ensemble_rows:
        analysis_results = pd.concat([analysis_results, pd.DataFrame(ensemble_rows)], ignore_index=True)
        seed_summary = hidden_objective_summary(analysis_results)
    candidate_summary = hidden_candidate_summary(seed_summary)

    rate_metrics = rate_controlled_metric_rows(predictions, final_results)
    precision_thresholds = precision_guard_thresholds(predictions)
    rate_metrics.to_csv(metrics_dir / "rate_controlled_threshold_metrics.csv", index=False)
    precision_thresholds.to_csv(metrics_dir / "precision_guard_thresholds.csv", index=False)

    selected_for_export = correlation_pruned_model_ids(predictions, seed_summary, args.ensemble_pool_size)
    selected_for_export.to_csv(metrics_dir / "correlation_pruned_ensemble_selection.csv", index=False)

    best_single_row = seed_summary[seed_summary["model_type"] == "CatBoost"].iloc[0]
    best_single_candidate = candidate_map[str(best_single_row["candidate"])]
    best_single_export = export_hidden_catboost_model(
        best_single_candidate,
        int(best_single_row["seed"]),
        raw_frames,
        base_features,
        categorical_cols,
        indicator_cols,
        importance_order,
        hard_negative_ids,
        output_dir,
        "best_hidden_balanced_single",
    )
    write_json(metrics_dir / "best_hidden_balanced_threshold_policy.json", threshold_policy(analysis_results, best_single_candidate.name))

    member_exports = []
    if selected_for_export.empty:
        selected_for_export = seed_summary[seed_summary["model_type"] == "CatBoost"].head(args.ensemble_pool_size).copy()
    for idx, row in enumerate(selected_for_export.head(args.ensemble_pool_size).to_dict("records")):
        candidate = candidate_map[str(row["candidate"])]
        seed = int(row["seed"])
        export = export_hidden_catboost_model(
            candidate,
            seed,
            raw_frames,
            base_features,
            categorical_cols,
            indicator_cols,
            importance_order,
            hard_negative_ids,
            output_dir,
            f"ensemble_model_{idx}_{sanitize_name(candidate.name)}_seed{seed}",
        )
        export["weight"] = 1.0
        export["selection_rank"] = idx + 1
        member_exports.append(export)

    panel_ensembles: dict[str, Any] = {}
    for panel in PANEL_NAMES:
        panel_rank = (
            seed_summary[seed_summary[MODEL_ID_COL].isin(selected_for_export[MODEL_ID_COL])]
            .sort_values([f"{panel.lower()}_f1" if f"{panel.lower()}_f1" in seed_summary.columns else "balanced_decision_score"], ascending=False)
        )
        panel_members = []
        for row in panel_rank.head(4).to_dict("records"):
            for member in member_exports:
                if member["candidate"] == row["candidate"] and int(member["seed"]) == int(row["seed"]):
                    panel_members.append(member)
                    break
        panel_ensembles[panel] = {"mode": "average", "members": panel_members or member_exports[:4]}

    manifest = {
        "base_dir": str(output_dir),
        "selection_summary": {
            "best_single": best_single_export,
            "member_count": len(member_exports),
            "policy": "balanced hidden-test decision score with KANSER guardrail and correlation-aware ensemble pruning",
        },
        "global_ensemble": {"mode": "average", "members": member_exports},
        "panel_ensembles": panel_ensembles,
        "threshold_policy": threshold_policy(analysis_results, "hidden_probability_ensemble") if ensemble_rows else threshold_policy(analysis_results, best_single_candidate.name),
    }
    write_json(output_dir / "ensemble_manifest.json", manifest)

    exports = {"best_single": best_single_export, "ensemble_manifest": "ensemble_manifest.json"}
    analysis_results.to_csv(metrics_dir / "all_metrics.csv", index=False)
    raw_results.to_csv(metrics_dir / "all_metrics_raw.csv", index=False)
    predictions.to_csv(predictions_dir / "validation_prediction_pool.csv", index=False)
    seed_summary.to_csv(metrics_dir / "seed_objectives.csv", index=False)
    candidate_summary.to_csv(metrics_dir / "candidate_summary.csv", index=False)
    top_rate_diagnostic(predictions, str(best_single_row["candidate"])).to_csv(metrics_dir / "top_rate_diagnostic.csv", index=False)
    optional_dependency_status().to_csv(metrics_dir / "optional_dependency_status.csv", index=False)
    leakage_schema_check(output_dir / "schemas").to_csv(metrics_dir / "leakage_schema_check.csv", index=False)
    write_json(metrics_dir / "selection_manifest.json", exports)
    write_summary(output_dir, seed_summary, candidate_summary, exports)
    print(f"Hidden test strategy written to {output_dir}")
    print(
        f"Best balanced: {best_single_row['candidate']} seed {int(best_single_row['seed'])} "
        f"decision={best_single_row['balanced_decision_score']:.4f} proxy={best_single_row['leaderboard_proxy']:.4f}"
    )


if __name__ == "__main__":
    main()
