from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold

from fine_f1_blend_search import ROOT, format_float, markdown_table, score_candidate, summary_rows
from train_catboost_panel_seed_ensemble import (
    PANEL_CONFIG,
    metric_row,
    model_params_for,
    serialize_preprocessor,
    summarize_results,
)
from train_catboost_preprocess_experiment import (
    DATA_ZIP,
    Preprocessor,
    best_f1_threshold,
    fill_validation_missing,
    load_frames,
    make_features,
)


SELECTION_OBJECTIVES = ["f1_then_mcc", "mcc_then_f1", "mcc_f1_constrained"]


@dataclass(frozen=True)
class FoldContext:
    fold: int
    train_idx: np.ndarray
    valid_idx: np.ndarray
    x_train: pd.DataFrame
    x_valid: pd.DataFrame
    cat_cols: list[str]
    shap_ranking: list[str]
    shap_importance: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CatBoost hyperparameter optimization with fold-local SHAP feature ranking.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--seeds", default="42,52,62", help="Comma-separated final ensemble seeds.")
    parser.add_argument("--hpo-seed", type=int, default=42, help="Single seed used during HPO candidate screening.")
    parser.add_argument(
        "--validation-missing-policy",
        default="mean_mode",
        choices=["mean_mode", "median_mode", "observed"],
    )
    parser.add_argument(
        "--top-k-grid",
        default="60,100,160,240,all",
        help="Comma-separated SHAP top-k feature counts. Use 'all' for no feature filtering.",
    )
    parser.add_argument(
        "--selection-objective",
        default="f1_then_mcc",
        choices=SELECTION_OBJECTIVES,
        help="How to select one HPO candidate per panel.",
    )
    parser.add_argument(
        "--baseline-run",
        default=str(ROOT / "catboost" / "seyitkaangunes_03.06.2026-20.32"),
        help="Optional run used only by mcc_f1_constrained to keep panel F1 near a known baseline.",
    )
    parser.add_argument("--f1-tolerance", type=float, default=0.001, help="Allowed F1 loss for mcc_f1_constrained.")
    parser.add_argument("--shap-sample-size", type=int, default=700)
    parser.add_argument("--datasets", default="master,cftr,pah,kanser", help="Comma-separated panel list.")
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def parse_seeds(value: str) -> list[int]:
    seeds = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def parse_top_k_grid(value: str) -> list[int | None]:
    output: list[int | None] = []
    for part in value.split(","):
        token = part.strip().lower()
        if not token:
            continue
        if token == "all":
            output.append(None)
        else:
            parsed = int(token)
            if parsed <= 0:
                raise ValueError("Top-k values must be positive.")
            output.append(parsed)
    if not output:
        raise ValueError("At least one top-k value is required.")
    return output


def hpo_param_grid(panel_default: dict[str, Any]) -> dict[str, dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {
        "panel_default": dict(panel_default),
        "depth4_l2_10_lr025": {
            **panel_default,
            "iterations": 650,
            "depth": 4,
            "learning_rate": 0.025,
            "l2_leaf_reg": 10,
            "random_strength": 2,
            "bagging_temperature": 1.0,
        },
        "depth5_l2_8_lr03": {
            **panel_default,
            "iterations": 600,
            "depth": 5,
            "learning_rate": 0.03,
            "l2_leaf_reg": 8,
            "random_strength": 1,
            "bagging_temperature": 0.7,
        },
        "depth6_l2_12_lr025": {
            **panel_default,
            "iterations": 700,
            "depth": 6,
            "learning_rate": 0.025,
            "l2_leaf_reg": 12,
            "random_strength": 1.5,
            "bagging_temperature": 0.8,
        },
        "sqrtbalanced_depth5_l2_8": {
            **panel_default,
            "iterations": 650,
            "depth": 5,
            "learning_rate": 0.03,
            "l2_leaf_reg": 8,
            "random_strength": 1,
            "bagging_temperature": 0.7,
            "auto_class_weights": "SqrtBalanced",
        },
    }
    return candidates


def cat_indices(frame: pd.DataFrame, cat_cols: list[str]) -> list[int]:
    return [frame.columns.get_loc(col) for col in cat_cols if col in frame.columns]


def selected_columns(x_train: pd.DataFrame, ranking: list[str], top_k: int | None) -> list[str]:
    if top_k is None:
        return list(x_train.columns)
    keep = [col for col in ranking if col in x_train.columns][: min(top_k, x_train.shape[1])]
    if not keep:
        raise ValueError("SHAP selected zero columns.")
    return keep


def fit_catboost(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    cat_cols: list[str],
    params: dict[str, Any],
    seed: int,
) -> CatBoostClassifier:
    model_params = dict(params)
    model_params["random_seed"] = int(seed)
    model = CatBoostClassifier(**model_params)
    model.fit(x_train, y_train, cat_features=cat_indices(x_train, cat_cols))
    return model


def shap_rank_features(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    cat_cols: list[str],
    params: dict[str, Any],
    seed: int,
    sample_size: int,
) -> tuple[list[str], pd.DataFrame]:
    model = fit_catboost(x_train, y_train, cat_cols, params, seed)
    if len(x_train) > sample_size:
        rng = np.random.default_rng(seed)
        sample_pos = np.sort(rng.choice(len(x_train), size=sample_size, replace=False))
        x_shap = x_train.iloc[sample_pos]
        y_shap = y_train[sample_pos]
    else:
        x_shap = x_train
        y_shap = y_train
    pool = Pool(x_shap, y_shap, cat_features=cat_indices(x_train, cat_cols))
    shap_values = model.get_feature_importance(pool, type="ShapValues")
    mean_abs = np.abs(shap_values[:, :-1]).mean(axis=0)
    importance = (
        pd.DataFrame({"feature": list(x_train.columns), "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance["shap_rank"] = np.arange(1, len(importance) + 1)
    return importance["feature"].tolist(), importance


def fold_contexts(
    name: str,
    df: pd.DataFrame,
    config: dict[str, Any],
    validation_missing_policy: str,
    screening_params: dict[str, Any],
    hpo_seed: int,
    shap_sample_size: int,
) -> tuple[list[FoldContext], dict[str, Any]]:
    x_raw, y = make_features(df)
    n_min = int(pd.Series(y).value_counts().min())
    n_splits = min(5, n_min)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    contexts: list[FoldContext] = []
    for fold, (train_idx, valid_idx) in enumerate(skf.split(x_raw, y), start=1):
        x_train_raw = x_raw.iloc[train_idx]
        x_valid_raw = fill_validation_missing(x_raw.iloc[valid_idx], x_train_raw, validation_missing_policy)
        preprocessor = Preprocessor(
            variant=config["variant"],
            drop_missing_threshold=float(config["drop_missing_threshold"]),
        ).fit(x_train_raw)
        x_train, cat_cols = preprocessor.transform(x_train_raw)
        x_valid, _ = preprocessor.transform(x_valid_raw)
        ranking, shap_importance = shap_rank_features(
            x_train,
            y[train_idx],
            cat_cols,
            screening_params,
            hpo_seed + fold,
            shap_sample_size,
        )
        shap_importance.insert(0, "fold", fold)
        shap_importance.insert(0, "dataset", name)
        contexts.append(
            FoldContext(
                fold=fold,
                train_idx=train_idx,
                valid_idx=valid_idx,
                x_train=x_train,
                x_valid=x_valid,
                cat_cols=cat_cols,
                shap_ranking=ranking,
                shap_importance=shap_importance,
            )
        )

    schema = {
        "dataset": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "label_counts": {str(k): int(v) for k, v in df["Label"].value_counts().sort_index().items()},
        "raw_feature_count": int(x_raw.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_rate": float(df.isna().sum().sum() / df.size),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_variant_ids": int(df["Variant_ID"].duplicated().sum()),
        "panel_config": config,
    }
    return contexts, schema


def evaluate_hpo_candidates(
    name: str,
    df: pd.DataFrame,
    contexts: list[FoldContext],
    param_grid: dict[str, dict[str, Any]],
    top_k_grid: list[int | None],
    hpo_seed: int,
) -> pd.DataFrame:
    _, y = make_features(df)
    rows: list[dict[str, Any]] = []
    for param_name, params in param_grid.items():
        for top_k in top_k_grid:
            y_prob = np.full(len(df), np.nan, dtype=float)
            top_k_label = "all" if top_k is None else str(top_k)
            for ctx in contexts:
                cols = selected_columns(ctx.x_train, ctx.shap_ranking, top_k)
                x_train = ctx.x_train[cols]
                x_valid = ctx.x_valid[cols]
                cat_cols = [col for col in ctx.cat_cols if col in cols]
                model = fit_catboost(x_train, y[ctx.train_idx], cat_cols, params, hpo_seed + ctx.fold)
                y_prob[ctx.valid_idx] = model.predict_proba(x_valid)[:, 1]
            if np.isnan(y_prob).any():
                raise ValueError(f"NaN predictions for {name}/{param_name}/top_{top_k_label}")
            label = f"{param_name}|top_{top_k_label}"
            row = score_candidate(
                name,
                label,
                {"param_set": param_name, "top_k": top_k_label},
                y,
                y_prob,
            )
            row.update({"param_set": param_name, "top_k": top_k_label, "hpo_seed": hpo_seed})
            rows.append(row)
    return pd.DataFrame(rows)


def baseline_panel_f1(baseline_run: Path, dataset: str) -> float | None:
    for filename in ["selected_panel_blends.csv", "results_summary.csv"]:
        path = baseline_run / filename
        if not path.exists():
            continue
        df = pd.read_csv(path)
        part = df[df["dataset"].eq(dataset)]
        if part.empty:
            continue
        row = part.iloc[0]
        for col in ["f1_best_mcc_threshold", "f1_best_threshold_mean", "best_f1"]:
            if col in row.index:
                return float(row[col])
    return None


def select_hpo_config(
    candidate_scores: pd.DataFrame,
    objective: str,
    baseline_run: Path,
    f1_tolerance: float,
) -> pd.DataFrame:
    selected_rows: list[pd.Series] = []
    for dataset, group in candidate_scores.groupby("dataset", sort=True):
        pool = group.copy()
        if objective == "mcc_f1_constrained":
            baseline_f1 = baseline_panel_f1(baseline_run, dataset)
            if baseline_f1 is not None:
                constrained = pool[pool["f1_best_mcc_threshold"] >= baseline_f1 - f1_tolerance].copy()
                if not constrained.empty:
                    pool = constrained
            sort_cols = ["mcc_best_mcc_threshold", "f1_best_mcc_threshold", "balanced_accuracy_best_mcc_threshold", "pr_auc"]
        elif objective == "mcc_then_f1":
            sort_cols = ["mcc_best_mcc_threshold", "f1_best_mcc_threshold", "balanced_accuracy_best_mcc_threshold", "pr_auc"]
        else:
            sort_cols = ["f1_best_mcc_threshold", "mcc_best_mcc_threshold", "balanced_accuracy_best_mcc_threshold", "pr_auc"]
        selected_rows.append(pool.sort_values(sort_cols, ascending=False).iloc[0])
    return pd.DataFrame(selected_rows).reset_index(drop=True)


def train_selected_seed_ensemble(
    name: str,
    df: pd.DataFrame,
    config: dict[str, Any],
    selected: pd.Series,
    seeds: list[int],
    validation_missing_policy: str,
    hpo_seed: int,
    shap_sample_size: int,
    models_dir: Path,
    preprocessors_dir: Path,
    selected_features_dir: Path,
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    x_raw, y = make_features(df)
    model_params = hpo_param_grid(model_params_for(config))[str(selected["param_set"])]
    top_k = None if str(selected["top_k"]) == "all" else int(selected["top_k"])
    contexts, schema = fold_contexts(
        name,
        df,
        config,
        validation_missing_policy,
        model_params_for(config),
        hpo_seed,
        shap_sample_size,
    )

    fold_rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    importances: list[pd.Series] = []
    shap_importances: list[pd.DataFrame] = []

    for ctx in contexts:
        cols = selected_columns(ctx.x_train, ctx.shap_ranking, top_k)
        x_train = ctx.x_train[cols]
        x_valid = ctx.x_valid[cols]
        cat_cols = [col for col in ctx.cat_cols if col in cols]
        seed_probs: list[np.ndarray] = []
        seed_importances: list[pd.Series] = []
        for seed in seeds:
            model = fit_catboost(x_train, y[ctx.train_idx], cat_cols, model_params, seed + ctx.fold)
            seed_probs.append(model.predict_proba(x_valid)[:, 1])
            seed_importances.append(pd.Series(model.get_feature_importance(), index=x_train.columns))

        y_prob = np.mean(seed_probs, axis=0)
        best_threshold, best_f1 = best_f1_threshold(y[ctx.valid_idx], y_prob)
        row_05 = metric_row(y[ctx.valid_idx], y_prob, 0.5)
        row_best = metric_row(y[ctx.valid_idx], y_prob, best_threshold)
        fold_rows.append(
            {
                "dataset": name,
                "fold": ctx.fold,
                "n_train": int(len(ctx.train_idx)),
                "n_valid": int(len(ctx.valid_idx)),
                "n_seeds": int(len(seeds)),
                "seeds": ",".join(str(seed) for seed in seeds),
                "validation_missing_policy": validation_missing_policy,
                "variant": config["variant"],
                "drop_missing_threshold": float(config["drop_missing_threshold"]),
                "param_set": str(selected["param_set"]),
                "top_k": str(selected["top_k"]),
                "n_features_after_preprocessing": int(ctx.x_train.shape[1]),
                "n_features_selected_by_shap": int(len(cols)),
                "n_categorical_selected_by_shap": int(len(cat_cols)),
                "f1_05": row_05["f1"],
                "precision_05": row_05["precision"],
                "recall_05": row_05["recall"],
                "balanced_accuracy_05": row_05["balanced_accuracy"],
                "roc_auc": row_05["roc_auc"],
                "pr_auc": row_05["pr_auc"],
                "best_threshold": best_threshold,
                "f1_best_threshold": best_f1,
                "confusion_matrix_05": json.dumps(row_05["confusion_matrix"]),
                "confusion_matrix_best": json.dumps(row_best["confusion_matrix"]),
            }
        )
        pred_payload: dict[str, Any] = {
            "dataset": name,
            "fold": ctx.fold,
            "Variant_ID": df.iloc[ctx.valid_idx]["Variant_ID"].to_numpy(),
            "y_true": y[ctx.valid_idx],
            "y_prob": y_prob,
            "y_pred_05": (y_prob >= 0.5).astype(int),
            "y_pred_best_threshold": (y_prob >= best_threshold).astype(int),
            "best_threshold_for_fold": best_threshold,
            "param_set": str(selected["param_set"]),
            "top_k": str(selected["top_k"]),
        }
        for seed, probs in zip(seeds, seed_probs):
            pred_payload[f"y_prob_seed_{seed}"] = probs
        predictions.append(pd.DataFrame(pred_payload))
        importances.append(pd.concat(seed_importances, axis=1).mean(axis=1).rename(f"fold_{ctx.fold}"))
        shap_importances.append(ctx.shap_importance)

    final_preprocessor = Preprocessor(
        variant=config["variant"],
        drop_missing_threshold=float(config["drop_missing_threshold"]),
    ).fit(x_raw)
    x_final, final_cat_cols = final_preprocessor.transform(x_raw)
    final_ranking, final_shap_importance = shap_rank_features(
        x_final,
        y,
        final_cat_cols,
        model_params_for(config),
        hpo_seed,
        shap_sample_size,
    )
    final_cols = selected_columns(x_final, final_ranking, top_k)
    final_cat_cols = [col for col in final_cat_cols if col in final_cols]
    x_final_selected = x_final[final_cols]

    dataset_models_dir = models_dir / name
    dataset_models_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        model = fit_catboost(x_final_selected, y, final_cat_cols, model_params, seed)
        model.save_model(str(dataset_models_dir / f"seed_{seed}.cbm"))

    preprocessor_path = preprocessors_dir / f"{name}_preprocessor.json"
    preprocessor_path.write_text(
        json.dumps(serialize_preprocessor(final_preprocessor), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    selected_feature_payload = {
        "dataset": name,
        "param_set": str(selected["param_set"]),
        "top_k": str(selected["top_k"]),
        "selected_features": final_cols,
        "selected_categorical_features": final_cat_cols,
    }
    (selected_features_dir / f"{name}_selected_features.json").write_text(
        json.dumps(selected_feature_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    importance_df = pd.concat(importances, axis=1).fillna(0.0).mean(axis=1).sort_values(ascending=False).head(50)
    importance_df = importance_df.reset_index()
    importance_df.columns = ["feature", "mean_cv_importance"]
    importance_df.insert(0, "dataset", name)

    shap_df = (
        pd.concat(shap_importances, ignore_index=True)
        .groupby(["dataset", "feature"], as_index=False)
        .agg(mean_abs_shap=("mean_abs_shap", "mean"), mean_shap_rank=("shap_rank", "mean"))
        .sort_values(["dataset", "mean_abs_shap"], ascending=[True, False])
    )
    final_shap_importance.insert(0, "fold", "full_train")
    final_shap_importance.insert(0, "dataset", name)
    final_shap_df = final_shap_importance.copy()

    predictions_df = pd.concat(predictions, ignore_index=True)
    oof_threshold, oof_best_f1 = best_f1_threshold(
        predictions_df["y_true"].to_numpy(),
        predictions_df["y_prob"].to_numpy(),
    )
    oof_metrics_05 = metric_row(predictions_df["y_true"].to_numpy(), predictions_df["y_prob"].to_numpy(), 0.5)
    oof_metrics_best = metric_row(
        predictions_df["y_true"].to_numpy(),
        predictions_df["y_prob"].to_numpy(),
        oof_threshold,
    )
    threshold_row = {
        "dataset": name,
        "oof_best_threshold": oof_threshold,
        "oof_best_f1": oof_best_f1,
        "oof_f1_05": oof_metrics_05["f1"],
        "oof_precision_05": oof_metrics_05["precision"],
        "oof_recall_05": oof_metrics_05["recall"],
        "oof_balanced_accuracy_05": oof_metrics_05["balanced_accuracy"],
        "oof_roc_auc": oof_metrics_05["roc_auc"],
        "oof_pr_auc": oof_metrics_05["pr_auc"],
        "oof_precision_best": oof_metrics_best["precision"],
        "oof_recall_best": oof_metrics_best["recall"],
        "oof_balanced_accuracy_best": oof_metrics_best["balanced_accuracy"],
    }
    schema.update(
        {
            "final_feature_count": int(x_final.shape[1]),
            "selected_feature_count": int(len(final_cols)),
            "selected_categorical_features": final_cat_cols,
            "model_dir": f"models/{name}/",
            "preprocessor_file": f"preprocessors/{name}_preprocessor.json",
            "selected_features_file": f"selected_features/{name}_selected_features.json",
            "selected_param_set": str(selected["param_set"]),
            "selected_top_k": str(selected["top_k"]),
            "model_params": model_params,
        }
    )
    return fold_rows, predictions_df, importance_df, shap_df, schema, threshold_row


def selected_panel_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset, part in predictions.groupby("dataset", sort=True):
        rows.append(
            score_candidate(
                dataset,
                "catboost_shap_hpo_seed_ensemble",
                {"model": "catboost_shap_hpo_seed_ensemble"},
                part["y_true"].to_numpy(dtype=int),
                part["y_prob"].to_numpy(dtype=float),
            )
        )
    return pd.DataFrame(rows)


def write_notes(
    run_dir: Path,
    run_id: str,
    args: argparse.Namespace,
    selected_configs: pd.DataFrame,
    selected_summary: pd.DataFrame,
    threshold_df: pd.DataFrame,
    schemas: list[dict[str, Any]],
) -> None:
    selected_cols = [
        "dataset",
        "param_set",
        "top_k",
        "f1_best_mcc_threshold",
        "mcc_best_mcc_threshold",
        "balanced_accuracy_best_mcc_threshold",
        "tn_best_mcc_threshold",
        "fp_best_mcc_threshold",
        "fn_best_mcc_threshold",
        "tp_best_mcc_threshold",
    ]
    summary_float_cols = [
        "macro_accuracy",
        "macro_balanced_accuracy",
        "macro_mcc",
        "macro_f1",
        "accuracy",
        "balanced_accuracy",
        "mcc",
        "f1",
        "precision",
        "recall",
        "specificity",
    ]
    notes = f"""# CatBoost SHAP HPO - {run_id}

## Amaç
CatBoost için fold içi SHAP feature ranking kullanarak feature subset ve hiperparametre araması yapmak.

Kayıt konumu: `catboost/{run_id}/`

## Yöntem
- Validation splitleri `StratifiedKFold` ile eski koşularla aynı mantıkta kuruldu.
- Her fold içinde önce sadece train fold üzerinde screening CatBoost modeli eğitildi.
- CatBoost native `ShapValues` ile train fold SHAP önemleri çıkarıldı.
- SHAP sırasına göre `top_k` feature subsetleri denendi: `{args.top_k_grid}`.
- Her subset için CatBoost hiperparametre adayları OOF üzerinde karşılaştırıldı.
- Seçilen adaylar tekrar `{args.seeds}` seed ensemble olarak eğitildi.
- SHAP feature seçimi validasyon fold'una bakmadan yapıldı.

Selection objective: `{args.selection_objective}`.
Validation missing policy: `{args.validation_missing_policy}`.
HPO seed: `{args.hpo_seed}`.

## Seçilen Panel Ayarları
{markdown_table(format_float(selected_configs[selected_cols], [col for col in selected_cols if col not in {'dataset', 'param_set', 'top_k'}]))}

## Seçilen Seed Ensemble Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## OOF Threshold
| Veri seti | OOF best threshold | OOF best F1 | OOF F1@0.5 | OOF ROC-AUC | OOF PR-AUC |
|---|---:|---:|---:|---:|---:|
"""
    for _, row in threshold_df.sort_values("dataset").iterrows():
        notes += (
            f"| {row['dataset']} | {row['oof_best_threshold']:.4f} | {row['oof_best_f1']:.4f} | "
            f"{row['oof_f1_05']:.4f} | {row['oof_roc_auc']:.4f} | {row['oof_pr_auc']:.4f} |\n"
        )

    notes += """
## Veri ve Feature Özeti
| Veri seti | Satır | Ham feature | Preprocessed feature | SHAP seçilen feature | Eksik oranı |
|---|---:|---:|---:|---:|---:|
"""
    for schema in schemas:
        notes += (
            f"| {schema['dataset']} | {schema['rows']} | {schema['raw_feature_count']} | "
            f"{schema['final_feature_count']} | {schema['selected_feature_count']} | {schema['missing_rate']:.4f} |\n"
        )

    notes += """
## Dosyalar
- `hpo_candidate_scores.csv`: SHAP top-k ve hiperparametre adaylarının OOF skorları.
- `selected_hpo_configs.csv`: panel bazında seçilen adaylar.
- `cv_predictions.csv`: seçilen seed ensemble OOF olasılıkları.
- `selected_panel_scores.csv` ve `selected_summary.csv`: panel ve genel F1/MCC metrikleri.
- `shap_feature_importance.csv`: fold içi SHAP importance ortalaması.
- `feature_importance_top50.csv`: seçilen modellerin CatBoost importance ortalaması.
- `selected_features/*.json`: full train SHAP sıralamasından seçilen final feature listeleri.
- `models/<dataset>/seed_*.cbm`: full train üzerinde eğitilen final seed modelleri.
- `preprocessors/*.json`: preprocessing state.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "catboost" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    seeds = parse_seeds(args.seeds)
    top_k_grid = parse_top_k_grid(args.top_k_grid)
    datasets = [part.strip().lower() for part in args.datasets.split(",") if part.strip()]
    frames = load_frames()
    missing = sorted(set(datasets) - set(frames))
    if missing:
        raise ValueError(f"Unknown datasets: {missing}")

    models_dir = run_dir / "models"
    preprocessors_dir = run_dir / "preprocessors"
    selected_features_dir = run_dir / "selected_features"
    models_dir.mkdir(parents=True)
    preprocessors_dir.mkdir(parents=True)
    selected_features_dir.mkdir(parents=True)

    all_hpo_scores: list[pd.DataFrame] = []
    selected_configs: list[pd.Series] = []
    all_fold_rows: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []
    all_importances: list[pd.DataFrame] = []
    all_shap_importances: list[pd.DataFrame] = []
    schemas: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []

    for name in datasets:
        config = PANEL_CONFIG[name]
        panel_default_params = model_params_for(config)
        contexts, schema = fold_contexts(
            name,
            frames[name],
            config,
            args.validation_missing_policy,
            panel_default_params,
            args.hpo_seed,
            args.shap_sample_size,
        )
        param_grid = hpo_param_grid(panel_default_params)
        hpo_scores = evaluate_hpo_candidates(
            name,
            frames[name],
            contexts,
            param_grid,
            top_k_grid,
            args.hpo_seed,
        )
        all_hpo_scores.append(hpo_scores)
        selected = select_hpo_config(
            hpo_scores,
            args.selection_objective,
            Path(args.baseline_run).resolve(),
            args.f1_tolerance,
        ).iloc[0]
        selected_configs.append(selected)
        fold_rows, predictions_df, importance_df, shap_df, selected_schema, threshold_row = train_selected_seed_ensemble(
            name,
            frames[name],
            config,
            selected,
            seeds,
            args.validation_missing_policy,
            args.hpo_seed,
            args.shap_sample_size,
            models_dir,
            preprocessors_dir,
            selected_features_dir,
        )
        all_fold_rows.extend(fold_rows)
        all_predictions.append(predictions_df)
        all_importances.append(importance_df)
        all_shap_importances.append(shap_df)
        schemas.append(selected_schema)
        threshold_rows.append(threshold_row)

    hpo_scores_df = pd.concat(all_hpo_scores, ignore_index=True)
    selected_configs_df = pd.DataFrame(selected_configs).reset_index(drop=True)
    results_df = pd.DataFrame(all_fold_rows)
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    importance_df = pd.concat(all_importances, ignore_index=True)
    shap_df = pd.concat(all_shap_importances, ignore_index=True)
    threshold_df = pd.DataFrame(threshold_rows)
    results_summary = summarize_results(results_df)
    selected_scores = selected_panel_scores(predictions_df)
    selected_summary = summary_rows(selected_scores)

    hpo_scores_df.to_csv(run_dir / "hpo_candidate_scores.csv", index=False, float_format="%.17g")
    selected_configs_df.to_csv(run_dir / "selected_hpo_configs.csv", index=False, float_format="%.17g")
    results_df.to_csv(run_dir / "cv_results_by_fold.csv", index=False, float_format="%.17g")
    predictions_df.to_csv(run_dir / "cv_predictions.csv", index=False, float_format="%.17g")
    importance_df.to_csv(run_dir / "feature_importance_top50.csv", index=False, float_format="%.17g")
    shap_df.to_csv(run_dir / "shap_feature_importance.csv", index=False, float_format="%.17g")
    threshold_df.to_csv(run_dir / "oof_thresholds.csv", index=False, float_format="%.17g")
    results_summary.to_csv(run_dir / "results_summary.csv", index=False, float_format="%.17g")
    selected_scores.to_csv(run_dir / "selected_panel_scores.csv", index=False, float_format="%.17g")
    selected_summary.to_csv(run_dir / "selected_summary.csv", index=False, float_format="%.17g")

    params_payload = {
        "model_name": "catboost",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "source_zip": DATA_ZIP.name,
        "experiment_type": "catboost_shap_hpo_seed_ensemble",
        "seeds": seeds,
        "hpo_seed": args.hpo_seed,
        "validation_missing_policy": args.validation_missing_policy,
        "selection_objective": args.selection_objective,
        "top_k_grid": ["all" if item is None else item for item in top_k_grid],
        "shap_sample_size": args.shap_sample_size,
        "baseline_run": str(Path(args.baseline_run).resolve().relative_to(ROOT))
        if Path(args.baseline_run).resolve().is_relative_to(ROOT)
        else str(Path(args.baseline_run).resolve()),
        "panel_config": {name: PANEL_CONFIG[name] for name in datasets},
        "hpo_param_grid_by_dataset": {
            name: hpo_param_grid(model_params_for(PANEL_CONFIG[name])) for name in datasets
        },
        "selected_configs": selected_configs_df[["dataset", "param_set", "top_k", "blend"]].to_dict("records"),
        "datasets": schemas,
        "validation": {
            "type": "StratifiedKFold",
            "n_splits": "min(5, minority_class_count)",
            "shuffle": True,
            "random_state": 42,
            "shap_policy": "SHAP ranking is computed inside each train fold before validation prediction.",
        },
        "excluded_columns": ["Variant_ID", "Label"],
        "raw_data_policy": "Raw competition CSV/ZIP files are intentionally not copied into the git-tracked experiment folder.",
    }
    (run_dir / "model_params.json").write_text(json.dumps(params_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_notes(run_dir, run_id, args, selected_configs_df, selected_summary, threshold_df, schemas)

    print(run_dir)
    print(selected_configs_df[["dataset", "param_set", "top_k", "f1_best_mcc_threshold", "mcc_best_mcc_threshold", "fp_best_mcc_threshold", "fn_best_mcc_threshold"]].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
