from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from train_catboost_preprocess_experiment import (
    BASE_PARAMS,
    CATBOOST_PARAM_PRESETS,
    DATA_ZIP,
    ROOT,
    Preprocessor,
    best_f1_threshold,
    fill_validation_missing,
    load_frames,
    make_features,
)


PANEL_CONFIG: dict[str, dict[str, Any]] = {
    "cftr": {
        "variant": "drop_high_missing_row_missing_stats_native",
        "drop_missing_threshold": 0.90,
        "catboost_preset": "baseline",
        "single_model_run": "seyitkaangunes_18.05.2026-14.40",
    },
    "kanser": {
        "variant": "drop_high_missing_native",
        "drop_missing_threshold": 0.90,
        "catboost_preset": "baseline",
        "single_model_run": "seyitkaangunes_18.05.2026-14.31",
    },
    "master": {
        "variant": "rare_cat_drop_high_missing_row_missing_stats_native",
        "drop_missing_threshold": 0.90,
        "catboost_preset": "baseline",
        "single_model_run": "seyitkaangunes_18.05.2026-14.47",
    },
    "pah": {
        "variant": "drop_high_missing_row_missing_stats_native",
        "drop_missing_threshold": 0.90,
        "catboost_preset": "baseline",
        "single_model_run": "seyitkaangunes_18.05.2026-14.40",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train panel-specific CatBoost seed ensemble.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--seeds", default="42,52,62", help="Comma-separated random seeds.")
    parser.add_argument(
        "--validation-missing-policy",
        default="observed",
        choices=["mean_mode", "median_mode", "observed"],
    )
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def metric_row(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def summarize_results(results_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "f1_05",
        "precision_05",
        "recall_05",
        "balanced_accuracy_05",
        "roc_auc",
        "pr_auc",
        "best_threshold",
        "f1_best_threshold",
    ]
    rows: list[dict[str, Any]] = []
    for dataset, group in results_df.groupby("dataset"):
        row: dict[str, Any] = {"dataset": dataset}
        for col in metric_cols:
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_std"] = float(group[col].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("dataset")


def serialize_preprocessor(preprocessor: Preprocessor) -> dict[str, Any]:
    return {
        "variant": preprocessor.variant,
        "drop_missing_threshold": preprocessor.drop_missing_threshold,
        "numeric_cols": preprocessor.numeric_cols_,
        "categorical_cols": preprocessor.categorical_cols_,
        "drop_cols": preprocessor.drop_cols_,
        "impute_values": preprocessor.impute_values_,
        "indicator_cols": preprocessor.indicator_cols_,
        "clip_bounds": preprocessor.clip_bounds_,
        "rare_maps": {k: sorted(v) for k, v in (preprocessor.rare_maps_ or {}).items()},
    }


def model_params_for(config: dict[str, Any]) -> dict[str, Any]:
    params = dict(BASE_PARAMS)
    params.update(CATBOOST_PARAM_PRESETS[config["catboost_preset"]])
    return params


def train_dataset(
    name: str,
    df: pd.DataFrame,
    config: dict[str, Any],
    seeds: list[int],
    validation_missing_policy: str,
    models_dir: Path,
    preprocessors_dir: Path,
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    X_raw, y = make_features(df)
    n_min = int(pd.Series(y).value_counts().min())
    n_splits = min(5, n_min)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    model_params = model_params_for(config)
    fold_rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    importances: list[pd.Series] = []

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X_raw, y), start=1):
        X_train_raw = X_raw.iloc[train_idx]
        X_valid_raw = fill_validation_missing(X_raw.iloc[valid_idx], X_train_raw, validation_missing_policy)
        preprocessor = Preprocessor(
            variant=config["variant"],
            drop_missing_threshold=float(config["drop_missing_threshold"]),
        ).fit(X_train_raw)
        X_train, cat_cols = preprocessor.transform(X_train_raw)
        X_valid, _ = preprocessor.transform(X_valid_raw)
        cat_idx = [X_train.columns.get_loc(col) for col in cat_cols]

        seed_probs: list[np.ndarray] = []
        seed_importances: list[pd.Series] = []
        for seed in seeds:
            params = dict(model_params)
            params["random_seed"] = int(seed + fold)
            model = CatBoostClassifier(**params)
            model.fit(X_train, y[train_idx], cat_features=cat_idx)
            seed_probs.append(model.predict_proba(X_valid)[:, 1])
            seed_importances.append(pd.Series(model.get_feature_importance(), index=X_train.columns))

        y_prob = np.mean(seed_probs, axis=0)
        best_threshold, best_f1 = best_f1_threshold(y[valid_idx], y_prob)
        row_05 = metric_row(y[valid_idx], y_prob, 0.5)
        row_best = metric_row(y[valid_idx], y_prob, best_threshold)

        fold_rows.append(
            {
                "dataset": name,
                "fold": fold,
                "n_train": int(len(train_idx)),
                "n_valid": int(len(valid_idx)),
                "n_seeds": int(len(seeds)),
                "seeds": ",".join(str(seed) for seed in seeds),
                "validation_missing_policy": validation_missing_policy,
                "variant": config["variant"],
                "drop_missing_threshold": float(config["drop_missing_threshold"]),
                "catboost_preset": config["catboost_preset"],
                "n_features_after_preprocessing": int(X_train.shape[1]),
                "n_categorical_after_preprocessing": int(len(cat_cols)),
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
            "fold": fold,
            "Variant_ID": df.iloc[valid_idx]["Variant_ID"].to_numpy(),
            "y_true": y[valid_idx],
            "y_prob": y_prob,
            "y_pred_05": (y_prob >= 0.5).astype(int),
            "y_pred_best_threshold": (y_prob >= best_threshold).astype(int),
            "best_threshold_for_fold": best_threshold,
        }
        for seed, probs in zip(seeds, seed_probs):
            pred_payload[f"y_prob_seed_{seed}"] = probs
        predictions.append(pd.DataFrame(pred_payload))
        importances.append(pd.concat(seed_importances, axis=1).mean(axis=1).rename(f"fold_{fold}"))

    final_preprocessor = Preprocessor(
        variant=config["variant"],
        drop_missing_threshold=float(config["drop_missing_threshold"]),
    ).fit(X_raw)
    X_final, final_cat_cols = final_preprocessor.transform(X_raw)
    final_cat_idx = [X_final.columns.get_loc(col) for col in final_cat_cols]
    dataset_models_dir = models_dir / name
    dataset_models_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        params = dict(model_params)
        params["random_seed"] = int(seed)
        model = CatBoostClassifier(**params)
        model.fit(X_final, y, cat_features=final_cat_idx)
        model.save_model(str(dataset_models_dir / f"seed_{seed}.cbm"))

    preprocessor_path = preprocessors_dir / f"{name}_preprocessor.json"
    preprocessor_path.write_text(
        json.dumps(serialize_preprocessor(final_preprocessor), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    importance_df = pd.concat(importances, axis=1).fillna(0.0).mean(axis=1).sort_values(ascending=False).head(50)
    importance_df = importance_df.reset_index()
    importance_df.columns = ["feature", "mean_cv_importance"]
    importance_df.insert(0, "dataset", name)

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

    schema = {
        "dataset": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "label_counts": {str(k): int(v) for k, v in df["Label"].value_counts().sort_index().items()},
        "raw_feature_count": int(X_raw.shape[1]),
        "final_feature_count": int(X_final.shape[1]),
        "final_categorical_features": final_cat_cols,
        "missing_cells": int(df.isna().sum().sum()),
        "missing_rate": float(df.isna().sum().sum() / df.size),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_variant_ids": int(df["Variant_ID"].duplicated().sum()),
        "model_dir": f"models/{name}/",
        "preprocessor_file": f"preprocessors/{name}_preprocessor.json",
        "panel_config": config,
        "model_params": model_params,
    }
    return fold_rows, predictions_df, importance_df, schema, threshold_row


def compare_to_single_panel_baselines(summary_df: pd.DataFrame) -> pd.DataFrame:
    baseline_rows: list[dict[str, Any]] = []
    cols = [
        "f1_05_mean",
        "balanced_accuracy_05_mean",
        "roc_auc_mean",
        "pr_auc_mean",
        "f1_best_threshold_mean",
    ]
    for dataset, config in PANEL_CONFIG.items():
        baseline_path = ROOT / "catboost" / config["single_model_run"] / "results_summary.csv"
        baseline = pd.read_csv(baseline_path)
        row = baseline[baseline["dataset"].eq(dataset)].iloc[0]
        payload = {"dataset": dataset, "single_model_run": config["single_model_run"]}
        for col in cols:
            payload[f"{col}_single_panel"] = row[col]
        baseline_rows.append(payload)
    baseline_df = pd.DataFrame(baseline_rows)
    merged = summary_df.merge(baseline_df, on="dataset", how="left")
    for col in cols:
        merged[f"{col}_delta_vs_single_panel"] = merged[col] - merged[f"{col}_single_panel"]
    return merged


def write_notes(
    run_dir: Path,
    run_id: str,
    seeds: list[int],
    validation_missing_policy: str,
    schemas: list[dict[str, Any]],
    summary_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
) -> None:
    notes = f"""# CatBoost panel seed ensemble - {run_id}

## Amaç
Panel bazlı seçilmiş en iyi CatBoost preprocessing/model ayarlarını seed ensemble olarak çalıştırmak ve OOF threshold değerlerini çıkarmak.

Kayıt konumu: `catboost/{run_id}/`

## Ensemble
- Seeds: `{", ".join(str(seed) for seed in seeds)}`
- Validation missing policy: `{validation_missing_policy}`
- Her fold içinde aynı train/validation bölünmesiyle her seed ayrı model eğitildi; validasyon olasılıkları ortalanarak metrikler hesaplandı.
- Final klasörde her veri seti için full train üzerinde eğitilmiş seed modelleri `.cbm` olarak kaydedildi.

## Panel Ayarları
| Veri seti | Variant | Drop threshold | CatBoost preset | Tek model referansı |
|---|---|---:|---|---|
"""
    for schema in schemas:
        config = schema["panel_config"]
        notes += (
            f"| {schema['dataset']} | `{config['variant']}` | {config['drop_missing_threshold']:.2f} | "
            f"`{config['catboost_preset']}` | `{config['single_model_run']}` |\n"
        )

    notes += """
## CV Sonuçları
| Veri seti | F1@0.5 | En iyi fold eşiği F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
|---|---:|---:|---:|---:|---:|
"""
    for _, row in summary_df.iterrows():
        notes += (
            f"| {row['dataset']} | {row['f1_05_mean']:.4f} ± {row['f1_05_std']:.4f} | "
            f"{row['f1_best_threshold_mean']:.4f} ± {row['f1_best_threshold_std']:.4f} | "
            f"{row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f} | "
            f"{row['pr_auc_mean']:.4f} ± {row['pr_auc_std']:.4f} | "
            f"{row['balanced_accuracy_05_mean']:.4f} ± {row['balanced_accuracy_05_std']:.4f} |\n"
        )

    notes += """
## Panel Tek Model Referansına Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
"""
    for _, row in comparison_df.iterrows():
        notes += (
            f"| {row['dataset']} | {row['f1_05_mean_delta_vs_single_panel']:+.4f} | "
            f"{row['f1_best_threshold_mean_delta_vs_single_panel']:+.4f} | "
            f"{row['roc_auc_mean_delta_vs_single_panel']:+.4f} | "
            f"{row['pr_auc_mean_delta_vs_single_panel']:+.4f} | "
            f"{row['balanced_accuracy_05_mean_delta_vs_single_panel']:+.4f} |\n"
        )

    notes += """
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
## Dosyalar
- `model_params.json`: panel config, seed listesi, model parametreleri.
- `models/<dataset>/seed_*.cbm`: final seed ensemble modelleri.
- `preprocessors/*_preprocessor.json`: full-train preprocessing state.
- `results_summary.csv`: fold ortalama metrikleri.
- `comparison_to_single_panel.csv`: panel bazlı tek model referanslarına göre fark.
- `oof_thresholds.csv`: dataset bazlı OOF threshold önerileri.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: OOF ensemble ve seed olasılıkları.
- `feature_importance_top50.csv`: seed/fold ortalama feature importance.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "catboost" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")
    models_dir = run_dir / "models"
    preprocessors_dir = run_dir / "preprocessors"
    models_dir.mkdir(parents=True, exist_ok=True)
    preprocessors_dir.mkdir(parents=True, exist_ok=True)

    frames = load_frames()
    all_fold_rows: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []
    all_importances: list[pd.DataFrame] = []
    schemas: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []

    for name in ["master", "cftr", "pah", "kanser"]:
        fold_rows, predictions_df, importance_df, schema, threshold_row = train_dataset(
            name=name,
            df=frames[name],
            config=PANEL_CONFIG[name],
            seeds=seeds,
            validation_missing_policy=args.validation_missing_policy,
            models_dir=models_dir,
            preprocessors_dir=preprocessors_dir,
        )
        all_fold_rows.extend(fold_rows)
        all_predictions.append(predictions_df)
        all_importances.append(importance_df)
        schemas.append(schema)
        threshold_rows.append(threshold_row)

    results_df = pd.DataFrame(all_fold_rows)
    summary_df = summarize_results(results_df)
    comparison_df = compare_to_single_panel_baselines(summary_df)
    threshold_df = pd.DataFrame(threshold_rows)

    results_df.to_csv(run_dir / "cv_results_by_fold.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(run_dir / "cv_predictions.csv", index=False)
    pd.concat(all_importances, ignore_index=True).to_csv(run_dir / "feature_importance_top50.csv", index=False)
    summary_df.to_csv(run_dir / "results_summary.csv", index=False)
    comparison_df.to_csv(run_dir / "comparison_to_single_panel.csv", index=False)
    threshold_df.to_csv(run_dir / "oof_thresholds.csv", index=False)

    params_payload = {
        "model_name": "catboost",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "source_zip": DATA_ZIP.name,
        "experiment_type": "panel_specific_seed_ensemble",
        "seeds": seeds,
        "validation_missing_policy": args.validation_missing_policy,
        "panel_config": PANEL_CONFIG,
        "base_params": BASE_PARAMS,
        "catboost_param_presets": CATBOOST_PARAM_PRESETS,
        "datasets": schemas,
        "validation": {
            "type": "StratifiedKFold",
            "n_splits": "min(5, minority_class_count)",
            "shuffle": True,
            "random_state": 42,
            "threshold_policy": "Report default 0.5, per-fold F1-max threshold, and global OOF F1-max threshold.",
        },
        "excluded_columns": ["Variant_ID", "Label"],
        "raw_data_policy": "Raw competition CSV/ZIP files are intentionally not copied into the git-tracked experiment folder.",
    }
    (run_dir / "model_params.json").write_text(
        json.dumps(params_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_notes(run_dir, run_id, seeds, args.validation_missing_policy, schemas, summary_df, comparison_df, threshold_df)

    print(run_dir)
    print(summary_df.to_string(index=False))
    delta_cols = [
        "dataset",
        "f1_05_mean_delta_vs_single_panel",
        "f1_best_threshold_mean_delta_vs_single_panel",
        "roc_auc_mean_delta_vs_single_panel",
        "pr_auc_mean_delta_vs_single_panel",
        "balanced_accuracy_05_mean_delta_vs_single_panel",
    ]
    print(comparison_df[delta_cols].to_string(index=False))
    print(threshold_df.sort_values("dataset").to_string(index=False))


if __name__ == "__main__":
    main()
