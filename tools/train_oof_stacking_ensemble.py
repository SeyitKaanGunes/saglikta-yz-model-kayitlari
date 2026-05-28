from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from fine_f1_blend_search import (
    ROOT,
    SOURCES,
    aligned_predictions,
    counts_at_threshold,
    exact_best_thresholds,
    format_float,
    markdown_table,
    metrics_from_counts,
    summary_rows,
)


FEATURE_SETS = ["prob", "prob_logit_stats"]
OBJECTIVES = ["best_f1", "f1_05", "best_mcc", "balanced_accuracy_best_f1_threshold"]


@dataclass(frozen=True)
class MetaConfig:
    model: str
    feature_set: str
    params: dict[str, Any]
    sample_weight: str

    @property
    def label(self) -> str:
        param_text = "_".join(f"{key}-{value}" for key, value in sorted(self.params.items()))
        return f"{self.model}__{self.feature_set}__{self.sample_weight}__{param_text}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train cross-fitted OOF stacking models over existing base OOF probabilities.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--selection-objective", default="best_f1", choices=OBJECTIVES)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def clipped_logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def make_meta_features(frame: pd.DataFrame, feature_set: str) -> np.ndarray:
    probs = frame[SOURCES].to_numpy(dtype=float)
    if feature_set == "prob":
        return probs
    if feature_set == "prob_logit_stats":
        logits = clipped_logit(probs)
        stats = np.column_stack(
            [
                probs.mean(axis=1),
                probs.std(axis=1),
                probs.min(axis=1),
                probs.max(axis=1),
                np.median(probs, axis=1),
            ]
        )
        return np.column_stack([probs, logits, stats])
    raise ValueError(f"Unknown feature set: {feature_set}")


def config_grid(random_state: int) -> list[MetaConfig]:
    configs: list[MetaConfig] = []
    for feature_set in FEATURE_SETS:
        for sample_weight in ["none", "balanced"]:
            for c_value in [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
                configs.append(
                    MetaConfig(
                        model="logreg",
                        feature_set=feature_set,
                        sample_weight=sample_weight,
                        params={"C": c_value, "random_state": random_state},
                    )
                )
            for learning_rate in [0.03, 0.06]:
                for max_leaf_nodes in [3, 7]:
                    configs.append(
                        MetaConfig(
                            model="hgb",
                            feature_set=feature_set,
                            sample_weight=sample_weight,
                            params={
                                "learning_rate": learning_rate,
                                "max_leaf_nodes": max_leaf_nodes,
                                "max_iter": 80,
                                "l2_regularization": 0.05,
                                "random_state": random_state,
                            },
                        )
                    )
    return configs


def make_estimator(config: MetaConfig):
    if config.model == "logreg":
        estimator = LogisticRegression(
            C=float(config.params["C"]),
            max_iter=5000,
            solver="lbfgs",
            random_state=int(config.params["random_state"]),
        )
        return make_pipeline(StandardScaler(), estimator)
    if config.model == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=float(config.params["learning_rate"]),
            max_leaf_nodes=int(config.params["max_leaf_nodes"]),
            max_iter=int(config.params["max_iter"]),
            l2_regularization=float(config.params["l2_regularization"]),
            random_state=int(config.params["random_state"]),
        )
    raise ValueError(f"Unknown model: {config.model}")


def fit_estimator(config: MetaConfig, x_train: np.ndarray, y_train: np.ndarray):
    estimator = make_estimator(config)
    weights = None
    if config.sample_weight == "balanced":
        weights = compute_sample_weight(class_weight="balanced", y=y_train)

    if config.model == "logreg":
        fit_kwargs = {}
        if weights is not None:
            fit_kwargs["logisticregression__sample_weight"] = weights
        estimator.fit(x_train, y_train, **fit_kwargs)
    else:
        estimator.fit(x_train, y_train, sample_weight=weights)
    return estimator


def crossfit_predict(dataset_frame: pd.DataFrame, config: MetaConfig) -> tuple[np.ndarray, dict[int, Any]]:
    y_prob = np.zeros(len(dataset_frame), dtype=float)
    fold_models: dict[int, Any] = {}
    for fold in sorted(dataset_frame["fold"].unique()):
        train_mask = dataset_frame["fold"].ne(fold).to_numpy()
        valid_mask = ~train_mask
        x_train = make_meta_features(dataset_frame.loc[train_mask], config.feature_set)
        y_train = dataset_frame.loc[train_mask, "y_true"].to_numpy(dtype=int)
        x_valid = make_meta_features(dataset_frame.loc[valid_mask], config.feature_set)
        estimator = fit_estimator(config, x_train, y_train)
        y_prob[valid_mask] = estimator.predict_proba(x_valid)[:, 1]
        fold_models[int(fold)] = estimator
    return y_prob, fold_models


def score_predictions(dataset: str, config: MetaConfig, y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    best = exact_best_thresholds(y_true, y_prob)
    row: dict[str, Any] = {
        "dataset": dataset,
        "config_label": config.label,
        "model": config.model,
        "feature_set": config.feature_set,
        "sample_weight": config.sample_weight,
        "params_json": json.dumps(config.params, sort_keys=True),
        "best_f1_threshold": best["best_f1_threshold"],
        "best_mcc_threshold": best["best_mcc_threshold"],
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }
    for suffix, key in [
        ("05", "metrics_05"),
        ("best_f1_threshold", "best_f1_metrics"),
        ("best_mcc_threshold", "best_mcc_metrics"),
    ]:
        for metric_name, value in best[key].items():
            row[f"{metric_name}_{suffix}"] = float(value)
    for suffix, key in [
        ("05", "counts_05"),
        ("best_f1_threshold", "best_f1_counts"),
        ("best_mcc_threshold", "best_mcc_counts"),
    ]:
        for count_name, value in best[key].items():
            row[f"{count_name}_{suffix}"] = int(value)
    row["best_f1"] = row["f1_best_f1_threshold"]
    row["best_mcc"] = row["mcc_best_mcc_threshold"]
    row["f1_at_best_mcc_threshold"] = row["f1_best_mcc_threshold"]
    row["mcc_at_best_f1_threshold"] = row["mcc_best_f1_threshold"]
    row["balanced_accuracy_best_f1_threshold"] = row["balanced_accuracy_best_f1_threshold"]
    return row


def select_panel_configs(search_df: pd.DataFrame, objective: str) -> pd.DataFrame:
    if objective == "f1_05":
        sort_cols = ["dataset", "f1_05", "best_f1", "mcc_05", "roc_auc"]
    elif objective == "best_mcc":
        sort_cols = ["dataset", "best_mcc", "best_f1", "f1_05", "roc_auc"]
    elif objective == "balanced_accuracy_best_f1_threshold":
        sort_cols = ["dataset", "balanced_accuracy_best_f1_threshold", "best_f1", "best_mcc", "roc_auc"]
    else:
        sort_cols = ["dataset", "best_f1", "mcc_at_best_f1_threshold", "f1_05", "roc_auc"]
    return (
        search_df.sort_values(sort_cols, ascending=[True, *([False] * (len(sort_cols) - 1))])
        .groupby("dataset")
        .head(1)
        .copy()
        .reset_index(drop=True)
    )


def selected_oof_predictions(predictions: pd.DataFrame, selected: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[int, Any]]]:
    parts: list[pd.DataFrame] = []
    saved_models: dict[str, dict[int, Any]] = {}
    for _, row in selected.iterrows():
        dataset = str(row["dataset"])
        config = MetaConfig(
            model=str(row["model"]),
            feature_set=str(row["feature_set"]),
            sample_weight=str(row["sample_weight"]),
            params=json.loads(row["params_json"]),
        )
        group = predictions[predictions["dataset"].eq(dataset)].copy().reset_index(drop=True)
        y_prob, fold_models = crossfit_predict(group, config)
        group["y_prob"] = y_prob
        group["config_label"] = row["config_label"]
        group["best_f1_threshold"] = float(row["best_f1_threshold"])
        group["best_mcc_threshold"] = float(row["best_mcc_threshold"])
        group["y_pred_05"] = (group["y_prob"] >= 0.5).astype(int)
        group["y_pred_best_f1"] = (group["y_prob"] >= row["best_f1_threshold"]).astype(int)
        group["y_pred_best_mcc"] = (group["y_prob"] >= row["best_mcc_threshold"]).astype(int)
        parts.append(group[["dataset", "fold", "Variant_ID", "y_true", "y_prob", "config_label", "best_f1_threshold", "best_mcc_threshold", "y_pred_05", "y_pred_best_f1", "y_pred_best_mcc", *SOURCES]])
        saved_models[dataset] = fold_models
    return pd.concat(parts, ignore_index=True), saved_models


def fold_metrics(cv_predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (dataset, fold), group in cv_predictions.groupby(["dataset", "fold"]):
        y_true = group["y_true"].to_numpy(dtype=int)
        y_prob = group["y_prob"].to_numpy(dtype=float)
        for threshold_name, threshold in [
            ("05", 0.5),
            ("best_f1_threshold", float(group["best_f1_threshold"].iloc[0])),
            ("best_mcc_threshold", float(group["best_mcc_threshold"].iloc[0])),
        ]:
            counts = counts_at_threshold(y_true, y_prob, threshold)
            metrics = metrics_from_counts(counts)
            rows.append({"dataset": dataset, "fold": fold, "threshold_policy": threshold_name, "threshold": threshold, **counts, **metrics})
    return pd.DataFrame(rows).sort_values(["dataset", "fold", "threshold_policy"])


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "stacking" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")

    predictions = aligned_predictions().sort_values(["dataset", "fold", "Variant_ID"]).reset_index(drop=True)
    configs = config_grid(args.random_state)

    search_rows: list[dict[str, Any]] = []
    prediction_cache: dict[tuple[str, str], np.ndarray] = {}
    for dataset, group in predictions.groupby("dataset", sort=True):
        group = group.reset_index(drop=True)
        y_true = group["y_true"].to_numpy(dtype=int)
        for config in configs:
            y_prob, _ = crossfit_predict(group, config)
            prediction_cache[(dataset, config.label)] = y_prob
            search_rows.append(score_predictions(dataset, config, y_true, y_prob))

    search_df = pd.DataFrame(search_rows)
    selected = select_panel_configs(search_df, args.selection_objective)
    cv_predictions, fold_models = selected_oof_predictions(predictions, selected)
    selected_summary = summary_rows(selected)
    fold_df = fold_metrics(cv_predictions)

    run_dir.mkdir(parents=True)
    models_dir = run_dir / "models"
    models_dir.mkdir()
    for dataset, models in fold_models.items():
        for fold, model in models.items():
            joblib.dump(model, models_dir / f"{dataset}_fold{fold}.joblib")

    search_df.to_csv(run_dir / "config_search_results.csv", index=False)
    selected.to_csv(run_dir / "selected_panel_models.csv", index=False)
    cv_predictions.to_csv(run_dir / "cv_predictions.csv", index=False)
    selected_summary.to_csv(run_dir / "results_summary.csv", index=False)
    fold_df.to_csv(run_dir / "cv_results_by_fold.csv", index=False)

    params = {
        "model_name": "stacking",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "cross_fitted_oof_stacking_over_base_model_probabilities",
        "selection_objective": args.selection_objective,
        "random_state": args.random_state,
        "base_sources": SOURCES,
        "feature_sets": FEATURE_SETS,
        "config_count_per_panel": len(configs),
        "models_saved": "Fold-level meta-models for selected panel configs.",
    }
    (run_dir / "model_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    panel_cols = [
        "dataset",
        "config_label",
        "best_f1_threshold",
        "best_f1",
        "f1_05",
        "best_mcc",
        "mcc_05",
        "balanced_accuracy_best_f1_threshold",
        "balanced_accuracy_05",
        "fp_best_f1_threshold",
        "fn_best_f1_threshold",
    ]
    panel_float_cols = [
        "best_f1_threshold",
        "best_f1",
        "f1_05",
        "best_mcc",
        "mcc_05",
        "balanced_accuracy_best_f1_threshold",
        "balanced_accuracy_05",
    ]
    summary_float_cols = [
        "macro_accuracy",
        "macro_balanced_accuracy",
        "macro_mcc",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
        "accuracy",
        "balanced_accuracy",
        "mcc",
        "f1",
        "precision",
        "recall",
        "specificity",
    ]

    notes = f"""# OOF stacking ensemble - {run_id}

## Amaç
Mevcut beş base modelin OOF olasılıklarını meta-feature olarak kullanıp fold-out stacking denemek.

Bu koşuda her veri seti için fold bazında meta-model eğitilir: bir fold tahmin edilirken o fold meta-model eğitiminde kullanılmaz. Böylece doğrudan aynı satır üstünde fit edilen stacking kaçağı azaltılır.

Seçim objective: `{args.selection_objective}`.

## Kullanılan Featureler
- Base model olasılıkları: `{", ".join(SOURCES)}`.
- `prob_logit_stats` seçeneğinde olasılıkların logit dönüşümleri ve mean/std/min/max/median özetleri.

## Panel Bazlı Seçilen Meta Modeller
{markdown_table(format_float(selected[panel_cols], panel_float_cols))}

## Seçilen Stacking Özeti
{markdown_table(format_float(selected_summary, summary_float_cols))}

## Dosyalar
- `config_search_results.csv`: tüm stacking config arama sonuçları.
- `selected_panel_models.csv`: panel bazlı seçilen meta-model configleri.
- `cv_predictions.csv`: cross-fitted OOF stacking tahminleri.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `results_summary.csv`: macro ve pooled metrik özeti.
- `models/`: seçilen panel configleri için fold-level meta-model dosyaları.
- `model_params.json`: kaynak modeller ve arama alanı.

## Not
Stacking config seçimi yine OOF performansına göre yapıldığı için model-selection iyimserliği olabilir. Bu koşuyu final adayı olarak değil, weighted blend üstüne gerçek kazanç var mı diye kontrol deneyi olarak okumak gerekir.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[panel_cols].to_string(index=False))
    print(selected_summary.to_string(index=False))


if __name__ == "__main__":
    main()
