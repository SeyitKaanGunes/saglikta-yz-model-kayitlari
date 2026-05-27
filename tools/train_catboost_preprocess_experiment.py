from __future__ import annotations

import argparse
import json
import re
import zipfile
from dataclasses import dataclass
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


ROOT = Path(__file__).resolve().parents[1]
DATA_ZIP = ROOT / "EĞİTİM (TRAIN) SETLERİ.zip"
BASELINE_RESULTS = ROOT / "catboost" / "seyitkaangunes_18.05.2026-13.34" / "results_summary.csv"

BASE_PARAMS: dict[str, Any] = {
    "iterations": 300,
    "depth": 6,
    "learning_rate": 0.05,
    "loss_function": "Logloss",
    "eval_metric": "F1",
    "auto_class_weights": "Balanced",
    "random_seed": 42,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": -1,
}

CATBOOST_PARAM_PRESETS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "shallow_regularized": {
        "iterations": 600,
        "depth": 4,
        "learning_rate": 0.03,
        "l2_leaf_reg": 7,
        "random_strength": 2,
        "bagging_temperature": 1.0,
    },
    "conservative": {
        "iterations": 800,
        "depth": 5,
        "learning_rate": 0.025,
        "l2_leaf_reg": 10,
        "random_strength": 1,
        "bagging_temperature": 1.0,
    },
    "deeper_regularized": {
        "iterations": 600,
        "depth": 7,
        "learning_rate": 0.03,
        "l2_leaf_reg": 7,
        "random_strength": 1,
        "bagging_temperature": 0.5,
    },
    "sqrt_balanced": {
        "iterations": 600,
        "depth": 6,
        "learning_rate": 0.03,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bagging_temperature": 1.0,
        "auto_class_weights": "SqrtBalanced",
    },
}

VALIDATION_MISSING_POLICIES: dict[str, str] = {
    "observed": "Use validation folds exactly as observed in the train CSVs.",
    "median_mode": "Before preprocessing validation folds, fill numeric NaNs with train-fold medians and categorical NaNs with train-fold modes.",
    "mean_mode": "Before preprocessing validation folds, fill numeric NaNs with train-fold means and categorical NaNs with train-fold modes.",
}

VARIANT_DESCRIPTIONS: dict[str, str] = {
    "native": "CatBoost native NaN handling; categorical NA token only.",
    "mean_impute": "Numeric mean imputation fitted inside each training fold; no numeric missing indicators.",
    "median_impute": "Numeric median imputation fitted inside each training fold; no numeric missing indicators.",
    "clip_median_impute": "Clip numeric values to train-fold 0.5%-99.5% quantiles, then median-impute numeric values; no indicators.",
    "drop_high_missing_mean_impute": "Drop columns at the configured missingness threshold, then mean-impute numeric values; no indicators.",
    "drop_high_missing_median_impute": "Drop columns at the configured missingness threshold, then median-impute numeric values; no indicators.",
    "drop_high_missing_clip_mean_impute": "Drop columns at the configured missingness threshold, clip numeric values, then mean-impute numeric values; no indicators.",
    "drop_high_missing_clip_median_impute": "Drop columns at the configured missingness threshold, clip numeric values, then median-impute numeric values; no indicators.",
    "rare_cat_drop_high_missing_clip_median_impute": "Group rare categorical levels, drop columns at the configured missingness threshold, clip numeric values, then median-impute numeric values; no indicators.",
    "mean_impute_indicators": "Numeric mean imputation plus binary missing indicators for numeric columns missing in the training fold.",
    "median_impute_indicators": "Numeric median imputation plus binary missing indicators for numeric columns missing in the training fold.",
    "drop_high_missing_native": "Drop columns at the configured missingness threshold, then use native CatBoost NaN handling.",
    "drop_high_missing_row_missing_stats_native": "Drop columns at the configured missingness threshold, add row-level missingness/numeric-summary features, then use native CatBoost NaN handling.",
    "row_missing_stats_native": "Add row-level missingness and numeric-summary features, keep native CatBoost NaN handling.",
    "row_missing_stats_median_indicators": "Add row-level missingness/numeric-summary features, median-impute numeric values, and add missing indicators.",
    "row_missing_stats_clip_median_indicators": "Add row-level features, clip numeric values to train-fold 0.5%-99.5% quantiles, median-impute, and add missing indicators.",
    "rare_cat_drop_high_missing_row_missing_stats_native": "Group rare categorical levels, drop columns at the configured missingness threshold, add row-level features, then use native CatBoost NaN handling.",
    "rare_cat_row_missing_stats_native": "Group rare categorical levels inside each training fold, add row-level features, and keep native CatBoost NaN handling.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CatBoost preprocessing experiment on official train CSVs.")
    parser.add_argument(
        "--variant",
        required=True,
        choices=sorted(VARIANT_DESCRIPTIONS),
        help="Preprocessing variant to evaluate.",
    )
    parser.add_argument(
        "--github-login",
        default="seyitkaangunes",
        help="Lowercase GitHub account name used in the run folder.",
    )
    parser.add_argument(
        "--timestamp",
        default=None,
        help="Run timestamp in dd.MM.yyyy-HH.mm format. Defaults to local current minute.",
    )
    parser.add_argument(
        "--validation-missing-policy",
        default="observed",
        choices=sorted(VALIDATION_MISSING_POLICIES),
        help="How to handle missing values in validation folds before preprocessing.",
    )
    parser.add_argument(
        "--baseline-results",
        default=str(BASELINE_RESULTS),
        help="Path to a results_summary.csv file used for delta comparison.",
    )
    parser.add_argument(
        "--drop-missing-threshold",
        type=float,
        default=0.90,
        help="Training-fold missingness threshold for drop_high_missing variants.",
    )
    parser.add_argument(
        "--catboost-preset",
        default="baseline",
        choices=sorted(CATBOOST_PARAM_PRESETS),
        help="CatBoost parameter preset layered on top of the base params.",
    )
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def load_frames() -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(DATA_ZIP) as zf:
        for name in zf.namelist():
            if name.endswith(".csv") and not name.startswith("__MACOSX/"):
                short = Path(name).name.replace("YARISMA_TRAIN_", "").replace(".csv", "").lower()
                with zf.open(name) as handle:
                    frames[short] = pd.read_csv(handle)
    return frames


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    thresholds = np.unique(np.quantile(y_prob, np.linspace(0.02, 0.98, 97)))
    best_threshold = 0.5
    best_score = -1.0
    for threshold in thresholds:
        score = f1_score(y_true, (y_prob >= threshold).astype(int), zero_division=0)
        if score > best_score:
            best_threshold = float(threshold)
            best_score = float(score)
    return best_threshold, best_score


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


@dataclass
class Preprocessor:
    variant: str
    drop_missing_threshold: float = 0.90
    numeric_cols_: list[str] | None = None
    categorical_cols_: list[str] | None = None
    drop_cols_: list[str] | None = None
    impute_values_: dict[str, float] | None = None
    indicator_cols_: list[str] | None = None
    clip_bounds_: dict[str, tuple[float, float]] | None = None
    rare_maps_: dict[str, set[str]] | None = None

    @property
    def uses_mean(self) -> bool:
        return "mean_impute" in self.variant

    @property
    def uses_median(self) -> bool:
        return "median_impute" in self.variant

    @property
    def uses_indicators(self) -> bool:
        return "indicators" in self.variant

    @property
    def uses_row_features(self) -> bool:
        return "row_missing_stats" in self.variant or "rare_cat_row_missing_stats" in self.variant

    @property
    def uses_clipping(self) -> bool:
        return "clip" in self.variant

    @property
    def uses_drop_high_missing(self) -> bool:
        return "drop_high_missing" in self.variant

    @property
    def uses_rare_categories(self) -> bool:
        return "rare_cat" in self.variant

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        X_fit = X.copy()
        if self.uses_row_features:
            X_fit = self._add_row_features(X_fit)

        self.categorical_cols_ = [col for col in X_fit.columns if X_fit[col].dtype == "object"]
        self.numeric_cols_ = [col for col in X_fit.columns if col not in self.categorical_cols_]

        self.drop_cols_ = []
        if self.uses_drop_high_missing:
            self.drop_cols_ = [
                col
                for col in X_fit.columns
                if float(X_fit[col].isna().mean()) >= self.drop_missing_threshold
            ]

        kept_numeric = [col for col in self.numeric_cols_ if col not in self.drop_cols_]
        kept_categorical = [col for col in self.categorical_cols_ if col not in self.drop_cols_]

        self.indicator_cols_ = []
        if self.uses_indicators:
            self.indicator_cols_ = [col for col in kept_numeric if bool(X_fit[col].isna().any())]

        self.clip_bounds_ = {}
        if self.uses_clipping:
            for col in kept_numeric:
                series = pd.to_numeric(X_fit[col], errors="coerce")
                if series.notna().sum() == 0:
                    self.clip_bounds_[col] = (0.0, 0.0)
                else:
                    self.clip_bounds_[col] = (
                        float(series.quantile(0.005)),
                        float(series.quantile(0.995)),
                    )

        self.impute_values_ = {}
        if self.uses_mean or self.uses_median:
            for col in kept_numeric:
                series = pd.to_numeric(X_fit[col], errors="coerce")
                if series.notna().sum() == 0:
                    value = 0.0
                elif self.uses_mean:
                    value = float(series.mean())
                else:
                    value = float(series.median())
                self.impute_values_[col] = value

        self.rare_maps_ = {}
        if self.uses_rare_categories:
            min_count = 5
            for col in kept_categorical:
                values = X_fit[col].astype("object").where(X_fit[col].notna(), "__NA__").astype(str)
                counts = values.value_counts(dropna=False)
                self.rare_maps_[col] = set(counts[counts < min_count].index.astype(str))

        return self

    def transform(self, X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        Xt = X.copy()
        if self.uses_row_features:
            Xt = self._add_row_features(Xt)

        assert self.drop_cols_ is not None
        Xt = Xt.drop(columns=[col for col in self.drop_cols_ if col in Xt.columns])

        categorical_cols = [col for col in Xt.columns if Xt[col].dtype == "object"]
        numeric_cols = [col for col in Xt.columns if col not in categorical_cols]

        assert self.indicator_cols_ is not None
        indicator_data = {
            f"{col}__missing": Xt[col].isna().astype(int)
            for col in self.indicator_cols_
            if col in Xt.columns
        }
        if indicator_data:
            Xt = pd.concat([Xt, pd.DataFrame(indicator_data, index=Xt.index)], axis=1)

        assert self.clip_bounds_ is not None
        for col, (low, high) in self.clip_bounds_.items():
            if col in Xt.columns:
                Xt[col] = pd.to_numeric(Xt[col], errors="coerce").clip(low, high)

        assert self.impute_values_ is not None
        for col, value in self.impute_values_.items():
            if col in Xt.columns:
                Xt[col] = pd.to_numeric(Xt[col], errors="coerce").fillna(value)

        assert self.rare_maps_ is not None
        for col in categorical_cols:
            Xt[col] = Xt[col].astype("object").where(Xt[col].notna(), "__NA__").astype(str)
            if col in self.rare_maps_:
                rare_values = self.rare_maps_[col]
                Xt[col] = Xt[col].where(~Xt[col].isin(rare_values), "__RARE__")

        final_categorical_cols = [col for col in Xt.columns if Xt[col].dtype == "object"]
        return Xt, final_categorical_cols

    def _add_row_features(self, X: pd.DataFrame) -> pd.DataFrame:
        Xt = X.copy()
        feature_cols = [col for col in Xt.columns if col not in {"Variant_ID", "Label"}]
        groups = {
            "AL": [col for col in feature_cols if col.startswith("AL_")],
            "EK": [col for col in feature_cols if col.startswith("EK_")],
            "CAT": [col for col in feature_cols if col.startswith("CAT_")],
            "AA": [col for col in feature_cols if col.startswith("AA_")],
        }
        for group_name, cols in groups.items():
            if not cols:
                continue
            missing = Xt[cols].isna()
            Xt[f"row_missing_count_{group_name}"] = missing.sum(axis=1).astype(float)
            Xt[f"row_missing_rate_{group_name}"] = missing.mean(axis=1).astype(float)

        numeric_cols = [col for col in feature_cols if pd.api.types.is_numeric_dtype(Xt[col])]
        if numeric_cols:
            numeric = Xt[numeric_cols]
            Xt["row_numeric_missing_count"] = numeric.isna().sum(axis=1).astype(float)
            Xt["row_numeric_mean"] = numeric.mean(axis=1, skipna=True)
            Xt["row_numeric_std"] = numeric.std(axis=1, skipna=True).fillna(0.0)
            Xt["row_numeric_min"] = numeric.min(axis=1, skipna=True)
            Xt["row_numeric_max"] = numeric.max(axis=1, skipna=True)

        if "AA_1" in Xt.columns and "AA_2" in Xt.columns:
            aa1 = Xt["AA_1"].astype("object").where(Xt["AA_1"].notna(), "__NA__").astype(str)
            aa2 = Xt["AA_2"].astype("object").where(Xt["AA_2"].notna(), "__NA__").astype(str)
            Xt["AA_substitution"] = aa1 + ">" + aa2
            Xt["AA_same"] = (aa1 == aa2).astype(float)

        cat345 = [col for col in ["CAT_3", "CAT_4", "CAT_5"] if col in Xt.columns]
        if len(cat345) == 3:
            tmp = Xt[cat345].astype("object").where(Xt[cat345].notna(), "__NA__").astype(str)
            Xt["CAT_345_all_same"] = (
                (tmp["CAT_3"] == tmp["CAT_4"]) & (tmp["CAT_4"] == tmp["CAT_5"])
            ).astype(float)
        return Xt


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X = df.drop(columns=["Label", "Variant_ID"]).copy()
    y = df["Label"].astype(int).to_numpy()
    return X, y


def fill_validation_missing(X_valid: pd.DataFrame, X_train: pd.DataFrame, policy: str) -> pd.DataFrame:
    if policy == "observed":
        return X_valid

    X_filled = X_valid.copy()
    categorical_cols = [col for col in X_train.columns if X_train[col].dtype == "object"]
    numeric_cols = [col for col in X_train.columns if col not in categorical_cols]

    for col in numeric_cols:
        train_series = pd.to_numeric(X_train[col], errors="coerce")
        if train_series.notna().sum() == 0:
            value = 0.0
        elif policy == "mean_mode":
            value = float(train_series.mean())
        else:
            value = float(train_series.median())
        X_filled[col] = pd.to_numeric(X_filled[col], errors="coerce").fillna(value)

    for col in categorical_cols:
        train_series = X_train[col].dropna().astype(str)
        mode = train_series.mode(dropna=True)
        value = str(mode.iloc[0]) if not mode.empty else "__NA__"
        X_filled[col] = X_filled[col].astype("object").where(X_filled[col].notna(), value)

    return X_filled


def train_dataset(
    name: str,
    df: pd.DataFrame,
    variant: str,
    models_dir: Path,
    validation_missing_policy: str,
    drop_missing_threshold: float,
    model_params: dict[str, Any],
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    X_raw, y = make_features(df)
    n_min = int(pd.Series(y).value_counts().min())
    n_splits = min(5, n_min)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    importances: list[pd.Series] = []

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X_raw, y), start=1):
        X_train_raw = X_raw.iloc[train_idx]
        X_valid_raw = fill_validation_missing(X_raw.iloc[valid_idx], X_train_raw, validation_missing_policy)
        preprocessor = Preprocessor(variant=variant, drop_missing_threshold=drop_missing_threshold).fit(X_train_raw)
        X_train, cat_cols = preprocessor.transform(X_train_raw)
        X_valid, _ = preprocessor.transform(X_valid_raw)
        cat_idx = [X_train.columns.get_loc(col) for col in cat_cols]

        params = dict(model_params)
        params["random_seed"] = 42 + fold
        model = CatBoostClassifier(**params)
        model.fit(X_train, y[train_idx], cat_features=cat_idx)
        y_prob = model.predict_proba(X_valid)[:, 1]
        best_threshold, best_f1 = best_f1_threshold(y[valid_idx], y_prob)

        row_05 = metric_row(y[valid_idx], y_prob, 0.5)
        row_best = metric_row(y[valid_idx], y_prob, best_threshold)
        fold_rows.append(
            {
                "dataset": name,
                "fold": fold,
                "n_train": int(len(train_idx)),
                "n_valid": int(len(valid_idx)),
                "validation_missing_policy": validation_missing_policy,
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

        predictions.append(
            pd.DataFrame(
                {
                    "dataset": name,
                    "fold": fold,
                    "Variant_ID": df.iloc[valid_idx]["Variant_ID"].to_numpy(),
                    "y_true": y[valid_idx],
                    "y_prob": y_prob,
                    "y_pred_05": (y_prob >= 0.5).astype(int),
                    "y_pred_best_threshold": (y_prob >= best_threshold).astype(int),
                    "best_threshold_for_fold": best_threshold,
                }
            )
        )
        importances.append(pd.Series(model.get_feature_importance(), index=X_train.columns, name=f"fold_{fold}"))

    final_preprocessor = Preprocessor(variant=variant, drop_missing_threshold=drop_missing_threshold).fit(X_raw)
    X_final, final_cat_cols = final_preprocessor.transform(X_raw)
    final_cat_idx = [X_final.columns.get_loc(col) for col in final_cat_cols]
    final_model = CatBoostClassifier(**model_params)
    final_model.fit(X_final, y, cat_features=final_cat_idx)
    final_model.save_model(str(models_dir / f"{name}.cbm"))
    final_model.save_model(str(models_dir / f"{name}.json"), format="json")

    importance_df = pd.concat(importances, axis=1).fillna(0.0).mean(axis=1).sort_values(ascending=False).head(30)
    importance_df = importance_df.reset_index()
    importance_df.columns = ["feature", "mean_cv_importance"]
    importance_df.insert(0, "dataset", name)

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
        "model_file": f"models/{name}.cbm",
    }
    return fold_rows, pd.concat(predictions, ignore_index=True), importance_df, schema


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


def compare_to_baseline(summary_df: pd.DataFrame, baseline_results: Path) -> pd.DataFrame:
    if not baseline_results.exists():
        return pd.DataFrame()
    baseline = pd.read_csv(baseline_results)
    cols = [
        "f1_05_mean",
        "balanced_accuracy_05_mean",
        "roc_auc_mean",
        "pr_auc_mean",
        "f1_best_threshold_mean",
    ]
    merged = summary_df.merge(
        baseline[["dataset", *cols]],
        on="dataset",
        suffixes=("", "_baseline"),
    )
    for col in cols:
        merged[f"{col}_delta"] = merged[col] - merged[f"{col}_baseline"]
    return merged


def write_notes(
    run_dir: Path,
    run_id: str,
    variant: str,
    validation_missing_policy: str,
    drop_missing_threshold: float,
    catboost_preset: str,
    model_params: dict[str, Any],
    baseline_results: Path,
    schemas: list[dict[str, Any]],
    summary_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
) -> None:
    notes = f"""# CatBoost - {run_id}

## Amaç
Bu koşu, resmi eğitim verileri üzerinde CatBoost modelini aynı temel parametrelerle çalıştırıp yalnız preprocessing etkisini ölçmek için oluşturuldu.

Kayıt konumu: `catboost/{run_id}/`

## Preprocessing Varyantı
`{variant}`: {VARIANT_DESCRIPTIONS[variant]}

## Validation Missing Senaryosu
`{validation_missing_policy}`: {VALIDATION_MISSING_POLICIES[validation_missing_policy]}

Baseline karşılaştırma dosyası: `{baseline_results}`

## Model Ayarı
CatBoost preset: `{catboost_preset}`

```json
{json.dumps(model_params, ensure_ascii=False, indent=2)}
```

## Araştırma Notu
- CatBoost sayısal NaN değerleri native olarak işleyebilir ve varsayılan `nan_mode=Min` ile missing değerleri ayıran splitleri değerlendirebilir.
- CatBoost kategorik özelliklerde kendi categorical mekanizmasını kullanır; bu nedenle kategorikleri one-hot encode etmek yerine native categorical olarak vermek tercih edildi.
- Mean/median imputation ve missing indicator denemeleri fold içinde fit edildi; böylece validasyon fold'undan preprocessing istatistiği sızmadı.
- Testte missing değerlerin train ile aynı oranda gelmeyebileceği varsayımı için validation fold'u train fold istatistikleriyle missing'siz hale getiren ayrı senaryo eklendi.

## Veri Özeti
| Veri seti | Satır | Sütun | Label 0 | Label 1 | Eksik oranı | Final feature |
|---|---:|---:|---:|---:|---:|---:|
"""
    for schema in schemas:
        notes += (
            f"| {schema['dataset']} | {schema['rows']} | {schema['columns']} | "
            f"{schema['label_counts'].get('0', 0)} | {schema['label_counts'].get('1', 0)} | "
            f"{schema['missing_rate']:.4f} | {schema['final_feature_count']} |\n"
        )

    notes += """
## Ön İşleme
- `Variant_ID` model girdisinden çıkarıldı.
- `Label` hedef olarak ayrıldı.
- Kategorik kolonlarda eksik değerler `__NA__` token'ına çevrildi.
"""
    if "mean_impute" in variant:
        notes += "- Sayısal kolonlarda train fold ortalamasıyla imputation yapıldı.\n"
    if "median_impute" in variant:
        notes += "- Sayısal kolonlarda train fold medyanıyla imputation yapıldı.\n"
    if "indicators" in variant:
        notes += "- Train fold içinde eksik değer içeren sayısal kolonlar için binary missing indicator feature'ları eklendi.\n"
    if "drop_high_missing" in variant:
        notes += f"- Train fold içinde eksik oranı %{drop_missing_threshold * 100:.0f} ve üzeri olan kolonlar düşürüldü.\n"
    if "row_missing_stats" in variant or "rare_cat_row_missing_stats" in variant:
        notes += "- Satır bazlı eksik değer sayısı/oranı, numeric özet feature'ları, AA substitution ve CAT_3/4/5 tutarlılık feature'ları eklendi.\n"
    if "clip" in variant:
        notes += "- Sayısal değerler train fold 0.5%-99.5% quantile sınırlarına kırpıldı.\n"
    if "rare_cat" in variant:
        notes += "- Train fold içinde 5'ten az görülen kategorik seviyeler `__RARE__` altında toplandı.\n"

    notes += """
## Sonuç Özeti
| Veri seti | F1@0.5 | En iyi eşik F1 | ROC-AUC | PR-AUC | Balanced Acc@0.5 |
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

    if not comparison_df.empty:
        notes += """
## Baseline'a Göre Fark
| Veri seti | Delta F1@0.5 | Delta en iyi eşik F1 | Delta ROC-AUC | Delta PR-AUC | Delta Balanced Acc |
|---|---:|---:|---:|---:|---:|
"""
        for _, row in comparison_df.iterrows():
            notes += (
                f"| {row['dataset']} | {row['f1_05_mean_delta']:+.4f} | "
                f"{row['f1_best_threshold_mean_delta']:+.4f} | "
                f"{row['roc_auc_mean_delta']:+.4f} | "
                f"{row['pr_auc_mean_delta']:+.4f} | "
                f"{row['balanced_accuracy_05_mean_delta']:+.4f} |\n"
            )

    notes += """
## Dosyalar
- `model_params.json`: preprocessing varyantı, model parametreleri ve veri şeması.
- `models/*.cbm`: full train üzerinde eğitilmiş CatBoost modelleri.
- `models/*.json`: CatBoost JSON exportları.
- `results_summary.csv`: veri seti bazlı ortalama CV sonuçları.
- `comparison_to_baseline.csv`: önceki native CatBoost baseline'a göre farklar.
- `cv_results_by_fold.csv`: fold bazlı metrikler.
- `cv_predictions.csv`: out-of-fold tahminler.
- `feature_importance_top30.csv`: fold ortalamasıyla en yüksek feature importance değerleri.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not 0.0 < args.drop_missing_threshold <= 1.0:
        raise ValueError("--drop-missing-threshold must be in (0, 1].")
    baseline_results = Path(args.baseline_results)
    if not baseline_results.is_absolute():
        baseline_results = ROOT / baseline_results
    model_params = dict(BASE_PARAMS)
    model_params.update(CATBOOST_PARAM_PRESETS[args.catboost_preset])
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    login = safe_slug(args.github_login)
    run_id = f"{login}_{timestamp}"
    run_dir = ROOT / "catboost" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")
    models_dir = run_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    frames = load_frames()
    all_fold_rows: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []
    all_importances: list[pd.DataFrame] = []
    schemas: list[dict[str, Any]] = []

    for name in ["master", "cftr", "pah", "kanser"]:
        fold_rows, predictions, importance_df, schema = train_dataset(
            name,
            frames[name],
            args.variant,
            models_dir,
            args.validation_missing_policy,
            args.drop_missing_threshold,
            model_params,
        )
        all_fold_rows.extend(fold_rows)
        all_predictions.append(predictions)
        all_importances.append(importance_df)
        schemas.append(schema)

    results_df = pd.DataFrame(all_fold_rows)
    summary_df = summarize_results(results_df)
    comparison_df = compare_to_baseline(summary_df, baseline_results)

    results_df.to_csv(run_dir / "cv_results_by_fold.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(run_dir / "cv_predictions.csv", index=False)
    pd.concat(all_importances, ignore_index=True).to_csv(run_dir / "feature_importance_top30.csv", index=False)
    summary_df.to_csv(run_dir / "results_summary.csv", index=False)
    if not comparison_df.empty:
        comparison_df.to_csv(run_dir / "comparison_to_baseline.csv", index=False)

    params_payload = {
        "model_name": "catboost",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": login,
        "source_zip": DATA_ZIP.name,
        "preprocessing_variant": args.variant,
        "preprocessing_description": VARIANT_DESCRIPTIONS[args.variant],
        "validation_missing_policy": args.validation_missing_policy,
        "validation_missing_policy_description": VALIDATION_MISSING_POLICIES[args.validation_missing_policy],
        "drop_missing_threshold": args.drop_missing_threshold,
        "catboost_preset": args.catboost_preset,
        "baseline_results": str(baseline_results.relative_to(ROOT) if baseline_results.is_relative_to(ROOT) else baseline_results),
        "base_params": BASE_PARAMS,
        "catboost_preset_overrides": CATBOOST_PARAM_PRESETS[args.catboost_preset],
        "model_params": model_params,
        "datasets": schemas,
        "validation": {
            "type": "StratifiedKFold",
            "n_splits": "min(5, minority_class_count)",
            "shuffle": True,
            "random_state": 42,
            "threshold_policy": "Report default 0.5 and per-fold F1-maximizing threshold.",
        },
        "excluded_columns": ["Variant_ID", "Label"],
        "raw_data_policy": "Raw competition CSV/ZIP files are intentionally not copied into the git-tracked experiment folder.",
    }
    (run_dir / "model_params.json").write_text(json.dumps(params_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_notes(
        run_dir,
        run_id,
        args.variant,
        args.validation_missing_policy,
        args.drop_missing_threshold,
        args.catboost_preset,
        model_params,
        baseline_results,
        schemas,
        summary_df,
        comparison_df,
    )

    print(run_dir)
    print(summary_df.to_string(index=False))
    if not comparison_df.empty:
        delta_cols = [
            "dataset",
            "f1_05_mean_delta",
            "f1_best_threshold_mean_delta",
            "roc_auc_mean_delta",
            "pr_auc_mean_delta",
            "balanced_accuracy_05_mean_delta",
        ]
        print(comparison_df[delta_cols].to_string(index=False))


if __name__ == "__main__":
    main()
