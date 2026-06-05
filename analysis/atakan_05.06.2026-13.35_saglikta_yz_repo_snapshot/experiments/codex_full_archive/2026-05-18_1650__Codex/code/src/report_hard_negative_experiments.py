from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from perfection_experiments import OFFICIAL_RATIOS, write_json
from score_lift_experiments import PANEL_NAMES
from score_maximization_experiments import (
    ID_COL,
    MODEL_ID_COL,
    SAMPLE_WEIGHT_COL,
    TARGET_COL,
    ScoreCandidate,
    benign_heavy_validation,
    build_feature_frames,
    build_training_pools,
    candidate_grid,
    candidate_lookup,
    evaluation_rows,
    exclude_ids,
    fit_catboost_weighted,
    group_stratified_split,
    leaderboard_seed_objectives,
    prepare_train_valid,
    summarize_results,
    threshold_policy,
)
from teknofest_report_pipeline import (
    SEED,
    discover_input_files,
    feature_columns,
    infer_categorical_columns,
    infer_missing_indicator_columns,
    read_inputs,
)


@dataclass(frozen=True)
class HardNegativeVariant:
    name: str
    base_candidate_name: str
    hard_negative_multiplier: float
    hard_negative_quantile: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leakage-safe hard-negative reweighting experiments for report strategy."
    )
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/report_strategy"), type=Path)
    parser.add_argument("--seeds", default="7,19,42,2026")
    parser.add_argument("--export-best", action="store_true")
    return parser.parse_args()


def parse_seed_list(seed_text: str) -> list[int]:
    return [int(part.strip()) for part in seed_text.split(",") if part.strip()]


def cap_iterations(candidate: ScoreCandidate, cap: int) -> ScoreCandidate:
    params = dict(candidate.params)
    params["iterations"] = min(int(params.get("iterations", cap)), cap)
    return replace(candidate, params=params)


def add_hard_negative_weights(
    df: pd.DataFrame,
    hard_negative_ids: set[str],
    multiplier: float,
) -> pd.DataFrame:
    weighted = df.copy()
    if SAMPLE_WEIGHT_COL not in weighted.columns:
        weighted[SAMPLE_WEIGHT_COL] = 1.0
    mask = (
        weighted[ID_COL].astype(str).isin(hard_negative_ids)
        & (weighted[TARGET_COL].astype(int) == 0)
    )
    weighted.loc[mask, SAMPLE_WEIGHT_COL] = (
        weighted.loc[mask, SAMPLE_WEIGHT_COL].astype(float) * multiplier
    )
    return weighted


def mine_hard_negative_ids(
    candidate: ScoreCandidate,
    mining_df: pd.DataFrame,
    base_features: list[str],
    categorical_cols: list[str],
    importance_order: list[str],
    seed: int,
    quantile: float,
) -> tuple[set[str], dict[str, Any]]:
    labels = mining_df[TARGET_COL].astype(int).reset_index(drop=True)
    if labels.nunique() < 2 or labels.value_counts().min() < 3:
        return set(), {
            "mine_rows": int(len(mining_df)),
            "hard_negative_count": 0,
            "hard_negative_cutoff": np.nan,
        }

    mine_candidate = cap_iterations(candidate, 260)
    n_splits = int(min(3, labels.value_counts().min()))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = np.full(len(mining_df), np.nan, dtype=float)

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(mining_df, labels, mining_df[ID_COL].astype(str)),
        start=1,
    ):
        fold_train = mining_df.iloc[train_idx].copy()
        fold_valid = mining_df.iloc[valid_idx].copy()
        train_prepared, valid_prepared, selected, cats, _schema_extra = prepare_train_valid(
            mine_candidate,
            fold_train,
            fold_valid,
            base_features,
            categorical_cols,
            importance_order,
            seed + fold,
        )
        model = fit_catboost_weighted(
            train_prepared,
            valid_prepared,
            selected,
            cats,
            mine_candidate.params,
            seed + fold,
        )
        scores[valid_idx] = model.predict_proba(valid_prepared[selected])[:, 1]

    neg_mask = labels.to_numpy() == 0
    neg_scores = scores[neg_mask]
    neg_scores = neg_scores[~np.isnan(neg_scores)]
    if len(neg_scores) == 0:
        return set(), {
            "mine_rows": int(len(mining_df)),
            "hard_negative_count": 0,
            "hard_negative_cutoff": np.nan,
        }

    cutoff = float(np.quantile(neg_scores, quantile))
    hard_mask = neg_mask & (scores >= cutoff)
    hard_ids = set(mining_df.loc[hard_mask, ID_COL].astype(str))
    return hard_ids, {
        "mine_rows": int(len(mining_df)),
        "hard_negative_count": int(len(hard_ids)),
        "hard_negative_cutoff": cutoff,
        "hard_negative_quantile": float(quantile),
    }


def validation_sets(frames: dict[str, pd.DataFrame], seed: int) -> dict[tuple[str, str], pd.DataFrame]:
    valid_sets: dict[tuple[str, str], pd.DataFrame] = {
        ("MASTER", "balanced_like_train"): group_stratified_split(frames["MASTER"], seed)[1],
        (
            "MASTER",
            "official_like_master",
        ): benign_heavy_validation(frames["MASTER"], seed, OFFICIAL_RATIOS["MASTER"], max_neg=500),
    }
    master_ids = set(frames["MASTER"][ID_COL].astype(str))
    for panel in PANEL_NAMES:
        valid_sets[(panel, "panel_no_overlap")] = frames[panel][
            ~frames[panel][ID_COL].astype(str).isin(master_ids)
        ].copy()
    return valid_sets


def evaluate_variant_seed(
    variant: HardNegativeVariant,
    candidate: ScoreCandidate,
    seed: int,
    frames: dict[str, pd.DataFrame],
    pools: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    importance_order: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pool = pools[candidate.training_pool]
    valid_sets = validation_sets(frames, seed)
    heldout_ids: set[str] = set()
    for valid_df in valid_sets.values():
        heldout_ids.update(valid_df[ID_COL].astype(str))

    mining_df = exclude_ids(pool, heldout_ids)
    hard_ids, mining_info = mine_hard_negative_ids(
        candidate,
        mining_df,
        features,
        categorical_cols,
        importance_order,
        seed,
        variant.hard_negative_quantile,
    )

    rows: list[dict[str, Any]] = []
    model_id = f"{variant.name}__seed{seed}__hard_negative"
    for (dataset, split_name), valid_df in valid_sets.items():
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
        train_prepared = add_hard_negative_weights(
            train_prepared,
            hard_ids,
            variant.hard_negative_multiplier,
        )
        use_eval = valid_prepared if dataset == "MASTER" else None
        model = fit_catboost_weighted(
            train_prepared,
            use_eval,
            selected,
            cats,
            candidate.params,
            seed,
        )
        score = model.predict_proba(valid_prepared[selected])[:, 1]
        split_rows = evaluation_rows(
            candidate,
            model_id,
            dataset,
            split_name,
            len(train_prepared),
            valid_prepared[TARGET_COL],
            score,
            seed,
            "hard_negative",
        )
        for row in split_rows:
            row["candidate"] = variant.name
            row["base_candidate"] = candidate.name
            row["hard_negative_multiplier"] = variant.hard_negative_multiplier
            row["hard_negative_quantile"] = variant.hard_negative_quantile
            row.update(mining_info)
        rows.extend(split_rows)

    mining_info.update(
        {
            "candidate": variant.name,
            "base_candidate": candidate.name,
            "seed": seed,
            "hard_negative_multiplier": variant.hard_negative_multiplier,
        }
    )
    return rows, mining_info


def export_hard_negative_model(
    variant: HardNegativeVariant,
    candidate: ScoreCandidate,
    raw_frames: dict[str, pd.DataFrame],
    base_features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    importance_order: list[str],
    output_dir: Path,
    model_name: str,
    seed: int,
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
    hard_ids, mining_info = mine_hard_negative_ids(
        candidate,
        pool,
        features,
        cats,
        importance_order,
        seed,
        variant.hard_negative_quantile,
    )
    train_prepared, _valid, selected, selected_cats, schema_extra = prepare_train_valid(
        candidate,
        pool,
        None,
        features,
        cats,
        importance_order,
        seed,
    )
    train_prepared = add_hard_negative_weights(
        train_prepared,
        hard_ids,
        variant.hard_negative_multiplier,
    )
    model = fit_catboost_weighted(
        train_prepared,
        None,
        selected,
        selected_cats,
        candidate.params,
        seed,
    )
    model_path = output_dir / "models" / f"{model_name}.cbm"
    schema_path = output_dir / "schemas" / f"{model_name}.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    schema.update(schema_extra)
    schema["feature_columns"] = selected
    schema["categorical_columns"] = selected_cats
    schema["candidate"] = variant.name
    schema["base_candidate"] = candidate.name
    schema["catboost_params"] = candidate.params
    schema["training_pool"] = candidate.training_pool
    schema["training_seed"] = seed
    schema["hard_negative_reweighting"] = {
        "multiplier": variant.hard_negative_multiplier,
        "quantile": variant.hard_negative_quantile,
        "selection": "OOF predictions on the training pool only",
        **mining_info,
    }
    write_json(schema_path, schema)
    return {
        "candidate": variant.name,
        "base_candidate": candidate.name,
        "seed": seed,
        "model_path": str(model_path.relative_to(output_dir)),
        "schema_path": str(schema_path.relative_to(output_dir)),
        **mining_info,
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    (output_dir / "schemas").mkdir(parents=True, exist_ok=True)

    raw_frames = read_inputs(discover_input_files(args.data_root.resolve()))
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)
    importance_order_path = args.data_root / "outputs/metrics/master_feature_importance.csv"
    if importance_order_path.exists():
        importance_order = pd.read_csv(importance_order_path)["feature"].astype(str).tolist()
    else:
        importance_order = []

    candidates = candidate_lookup(candidate_grid(25))
    variants = [
        HardNegativeVariant(
            "hn_scoremax_m2_q80",
            "random_6_group_fill_flags_panel_weighted_all_labeled_d5",
            2.0,
            0.80,
        ),
        HardNegativeVariant(
            "hn_scoremax_m3_q85",
            "random_6_group_fill_flags_panel_weighted_all_labeled_d5",
            3.0,
            0.85,
        ),
        HardNegativeVariant(
            "hn_official_m2_q80",
            "regularized_depth5_te_all_labeled",
            2.0,
            0.80,
        ),
        HardNegativeVariant(
            "hn_official_m3_q85",
            "regularized_depth5_te_all_labeled",
            3.0,
            0.85,
        ),
    ]
    seeds = parse_seed_list(args.seeds)

    cache: dict[tuple[str, str], tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, pd.DataFrame]]] = {}

    def get_cached(candidate: ScoreCandidate):
        key = (candidate.missing_strategy, candidate.feature_recipe)
        if key not in cache:
            frames, features, cats, _schema = build_feature_frames(
                raw_frames,
                base_features,
                categorical_cols,
                indicator_cols,
                candidate.missing_strategy,
                candidate.feature_recipe,
            )
            cache[key] = (frames, features, cats, build_training_pools(frames))
        return cache[key]

    all_rows: list[dict[str, Any]] = []
    mining_rows: list[dict[str, Any]] = []
    for variant in variants:
        candidate = candidates[variant.base_candidate_name]
        frames, features, cats, pools = get_cached(candidate)
        for seed in seeds:
            print(f"[hard-negative] {variant.name} seed={seed}", flush=True)
            rows, mining_info = evaluate_variant_seed(
                variant,
                candidate,
                seed,
                frames,
                pools,
                features,
                cats,
                importance_order,
            )
            all_rows.extend(rows)
            mining_rows.append(mining_info)
            pd.DataFrame(all_rows).to_csv(metrics_dir / "hard_negative_metrics_partial.csv", index=False)

    results = pd.DataFrame(all_rows)
    results.to_csv(metrics_dir / "hard_negative_metrics.csv", index=False)
    pd.DataFrame(mining_rows).to_csv(metrics_dir / "hard_negative_mining.csv", index=False)

    summary = summarize_results(results)
    seed_rank = leaderboard_seed_objectives(results)
    summary.to_csv(metrics_dir / "hard_negative_candidate_summary.csv", index=False)
    seed_rank.to_csv(metrics_dir / "hard_negative_seed_objectives.csv", index=False)

    official_rows = results[
        (results["dataset"] == "MASTER")
        & (results["split_name"] == "official_like_master")
        & (results["threshold_mode"] == "f1_tuned")
    ].sort_values(["f1", "mcc", "pr_auc"], ascending=False)
    best_export: dict[str, Any] = {}
    if args.export_best and not official_rows.empty:
        best = official_rows.iloc[0]
        variant_lookup = {variant.name: variant for variant in variants}
        best_variant = variant_lookup[str(best["candidate"])]
        best_candidate = candidates[best_variant.base_candidate_name]
        best_export = export_hard_negative_model(
            best_variant,
            best_candidate,
            raw_frames,
            base_features,
            categorical_cols,
            indicator_cols,
            importance_order,
            output_dir,
            "best_hard_negative_official_like",
            int(best["seed"]),
        )
        write_json(
            metrics_dir / "best_hard_negative_threshold_policy.json",
            threshold_policy(results, best_variant.name),
        )

    report = {
        "best_official_like": official_rows.iloc[0].to_dict() if not official_rows.empty else {},
        "best_leaderboard_proxy": seed_rank.iloc[0].to_dict() if not seed_rank.empty else {},
        "export": best_export,
    }
    write_json(metrics_dir / "hard_negative_report.json", report)
    print(f"Hard-negative metrics written to {metrics_dir / 'hard_negative_metrics.csv'}")


if __name__ == "__main__":
    main()
