from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ID_COL = "Variant_ID"
TARGET_COL = "Label"
DATASET_ORDER = ("MASTER", "KANSER", "PAH", "CFTR")
CAT_PREFIXES = ("CAT_", "AA_")
SEED = 42
REPEAT_SEEDS = (
    42,
    123,
    2026,
    7,
    19,
    73,
    101,
    202,
    404,
    808,
    1601,
    3203,
    6407,
    9001,
    11235,
    14142,
    17321,
    22361,
    27182,
    31415,
)

CATBOOST_PARAMS = {
    "iterations": 300,
    "depth": 6,
    "learning_rate": 0.05,
    "auto_class_weights": "Balanced",
    "random_seed": SEED,
    "loss_function": "Logloss",
    "eval_metric": "F1",
    "verbose": False,
    "allow_writing_files": False,
}


@dataclass
class DatasetQuality:
    dataset: str
    source_file: str
    rows: int
    columns: int
    feature_columns: int
    label_0: int
    label_1: int
    missing_feature_cells: int
    missing_feature_rate: float
    duplicate_variant_id_rows: int
    duplicate_variant_id_groups: int
    duplicate_full_rows: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the report-aligned Teknofest Health AI tabular pipeline."
    )
    parser.add_argument(
        "--data-root",
        default=".",
        type=Path,
        help="Workspace root that contains the training CSV folder.",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("outputs"),
        type=Path,
        help="Directory where processed data, metrics, and models are written.",
    )
    parser.add_argument(
        "--test-size",
        default=0.20,
        type=float,
        help="Stratified validation split size for each labelled dataset.",
    )
    parser.add_argument(
        "--benchmark-repeats",
        default=10,
        type=int,
        help="Number of repeated stratified CatBoost benchmark runs.",
    )
    parser.add_argument(
        "--threshold-step",
        default=0.01,
        type=float,
        help="Step size for validation F1 threshold search.",
    )
    return parser.parse_args()


def dataset_name(path: Path) -> str:
    upper_name = path.stem.upper()
    for name in DATASET_ORDER:
        if name in upper_name:
            return name
    return path.stem


def discover_input_files(root: Path) -> dict[str, Path]:
    files = {}
    for path in sorted(root.rglob("YARISMA_TRAIN_*.csv")):
        files[dataset_name(path)] = path
    missing = [name for name in DATASET_ORDER if name not in files]
    if missing:
        raise FileNotFoundError(f"Missing expected training files: {missing}")
    return {name: files[name] for name in DATASET_ORDER}


def read_inputs(files: dict[str, Path]) -> dict[str, pd.DataFrame]:
    frames = {}
    for name, path in files.items():
        frames[name] = pd.read_csv(path, low_memory=False)
        required = {ID_COL, TARGET_COL}
        missing = required.difference(frames[name].columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return frames


def feature_columns(frames: dict[str, pd.DataFrame]) -> list[str]:
    master_cols = [c for c in frames["MASTER"].columns if c not in {ID_COL, TARGET_COL}]
    for name, df in frames.items():
        current = [c for c in df.columns if c not in {ID_COL, TARGET_COL}]
        if current != master_cols:
            raise ValueError(f"{name} feature schema does not match MASTER.")
    return master_cols


def can_be_numeric(series_list: Iterable[pd.Series]) -> bool:
    for series in series_list:
        non_null = series.dropna()
        if non_null.empty:
            continue
        numeric = pd.to_numeric(non_null, errors="coerce")
        if numeric.isna().any():
            return False
    return True


def infer_categorical_columns(
    frames: dict[str, pd.DataFrame], features: list[str]
) -> list[str]:
    categorical = []
    for col in features:
        if col.startswith(CAT_PREFIXES):
            categorical.append(col)
            continue
        if not can_be_numeric(df[col] for df in frames.values()):
            categorical.append(col)
    return categorical


def infer_missing_indicator_columns(
    frames: dict[str, pd.DataFrame], numeric_cols: list[str]
) -> list[str]:
    indicator_cols = []
    for col in numeric_cols:
        combined = pd.concat(
            [pd.to_numeric(df[col], errors="coerce") for df in frames.values()],
            ignore_index=True,
        )
        if not combined.isna().any():
            continue
        non_null = combined.dropna()
        if non_null.empty:
            continue
        unique_values = set(non_null.astype(float).unique().tolist())
        if unique_values.issubset({0.0, 1.0}):
            indicator_cols.append(col)
    return indicator_cols


def preprocess_frame(
    df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
) -> pd.DataFrame:
    categorical = set(categorical_cols)
    indicators = set(indicator_cols)

    columns = {ID_COL: df[ID_COL].astype(str)}

    for col in features:
        if col in categorical:
            values = df[col].astype("string").fillna("NA")
            values = values.replace({"": "NA", "<NA>": "NA"})
            columns[col] = values.astype(str)
        else:
            values = pd.to_numeric(df[col], errors="coerce")
            fill_value = 1.0 if col in indicators else 0.0
            columns[col] = values.fillna(fill_value).astype(float)

    columns[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="raise").astype(int)
    return pd.DataFrame(columns, index=df.index)


def quality_summary(
    name: str,
    source: Path,
    raw: pd.DataFrame,
    features: list[str],
) -> DatasetQuality:
    label_counts = raw[TARGET_COL].value_counts(dropna=False)
    duplicate_variant_rows = int(raw.duplicated(ID_COL).sum())
    variant_group_counts = raw[ID_COL].value_counts(dropna=False)
    duplicate_variant_groups = int((variant_group_counts > 1).sum())
    missing_cells = int(raw[features].isna().sum().sum())
    total_feature_cells = len(raw) * len(features)
    return DatasetQuality(
        dataset=name,
        source_file=str(source),
        rows=int(len(raw)),
        columns=int(len(raw.columns)),
        feature_columns=int(len(features)),
        label_0=int(label_counts.get(0, 0)),
        label_1=int(label_counts.get(1, 0)),
        missing_feature_cells=missing_cells,
        missing_feature_rate=float(missing_cells / total_feature_cells),
        duplicate_variant_id_rows=duplicate_variant_rows,
        duplicate_variant_id_groups=duplicate_variant_groups,
        duplicate_full_rows=int(raw.duplicated().sum()),
    )


def safe_auc(metric_func, y_true: pd.Series, y_score: np.ndarray) -> float | None:
    if pd.Series(y_true).nunique() < 2:
        return None
    return float(metric_func(y_true, y_score))


def labels_at_threshold(y_score: np.ndarray, threshold: float) -> np.ndarray:
    return (y_score >= threshold).astype(int)


def metric_row(
    scope: str,
    train_rows: int,
    eval_rows: int,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float | int | str | None]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "scope": scope,
        "train_rows": int(train_rows),
        "eval_rows": int(eval_rows),
        "label_0": int((pd.Series(y_true) == 0).sum()),
        "label_1": int((pd.Series(y_true) == 1).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "pr_auc": safe_auc(average_precision_score, y_true, y_score),
        "roc_auc": safe_auc(roc_auc_score, y_true, y_score),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def metric_from_scores(
    scope: str,
    train_rows: int,
    y_true: pd.Series,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float | int | str | None]:
    y_pred = labels_at_threshold(y_score, threshold)
    return metric_row(scope, train_rows, len(y_true), y_true, y_pred, y_score, threshold)


def best_f1_threshold(
    y_true: pd.Series,
    y_score: np.ndarray,
    step: float,
) -> tuple[float, float]:
    thresholds = np.round(np.arange(0.05, 0.9500001, step), 6)
    candidates = []
    for threshold in thresholds:
        y_pred = labels_at_threshold(y_score, float(threshold))
        f1 = f1_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        # Prefer higher F1, then higher recall, then a threshold closer to 0.5.
        candidates.append((f1, recall, -abs(float(threshold) - 0.5), float(threshold)))
    best = max(candidates)
    return best[3], best[0]


def catboost_params(seed: int) -> dict[str, object]:
    params = dict(CATBOOST_PARAMS)
    params["random_seed"] = seed
    return params


def fit_catboost(
    train_df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    seed: int = SEED,
) -> CatBoostClassifier:
    cat_indices = [features.index(col) for col in categorical_cols]
    model = CatBoostClassifier(**catboost_params(seed))
    model.fit(
        train_df[features],
        train_df[TARGET_COL],
        cat_features=cat_indices,
    )
    return model


def evaluate_model(
    model: CatBoostClassifier,
    scope: str,
    train_rows: int,
    eval_df: pd.DataFrame,
    features: list[str],
    threshold: float = 0.5,
) -> dict[str, float | int | str | None]:
    y_true = eval_df[TARGET_COL]
    y_score = model.predict_proba(eval_df[features])[:, 1]
    return metric_from_scores(scope, train_rows, y_true, y_score, threshold)


def prediction_frame(
    model: CatBoostClassifier,
    dataset: str,
    eval_df: pd.DataFrame,
    features: list[str],
    tuned_threshold: float,
) -> pd.DataFrame:
    y_score = model.predict_proba(eval_df[features])[:, 1]
    return pd.DataFrame(
        {
            "dataset": dataset,
            ID_COL: eval_df[ID_COL].to_numpy(),
            "label": eval_df[TARGET_COL].to_numpy(),
            "probability_pathogenic": y_score,
            "prediction_default_0_5": labels_at_threshold(y_score, 0.5),
            "prediction_tuned": labels_at_threshold(y_score, tuned_threshold),
            "tuned_threshold": tuned_threshold,
        }
    )


def stratified_validation_metrics(
    name: str,
    df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    test_size: float,
    threshold_step: float,
    seed: int = SEED,
) -> tuple[
    dict[str, float | int | str | None],
    dict[str, float | int | str | None],
    CatBoostClassifier,
    pd.DataFrame,
    float,
]:
    train_df, valid_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[TARGET_COL],
    )
    model = fit_catboost(train_df, features, categorical_cols, seed=seed)
    y_score = model.predict_proba(valid_df[features])[:, 1]
    threshold, _ = best_f1_threshold(valid_df[TARGET_COL], y_score, threshold_step)
    default_metrics = evaluate_model(
        model,
        f"{name}_stratified_validation_default",
        len(train_df),
        valid_df,
        features,
        threshold=0.5,
    )
    tuned_metrics = evaluate_model(
        model,
        f"{name}_stratified_validation_tuned",
        len(train_df),
        valid_df,
        features,
        threshold=threshold,
    )
    predictions = prediction_frame(model, name, valid_df, features, threshold)
    predictions["split"] = "validation"
    predictions["seed"] = seed
    return default_metrics, tuned_metrics, model, predictions, threshold


def benchmark_seeds(repeats: int) -> list[int]:
    if repeats <= 0:
        return []
    if repeats <= len(REPEAT_SEEDS):
        return list(REPEAT_SEEDS[:repeats])
    extra = [REPEAT_SEEDS[-1] + 7919 * i for i in range(1, repeats - len(REPEAT_SEEDS) + 1)]
    return list(REPEAT_SEEDS) + extra


def repeated_catboost_benchmark(
    processed_frames: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    test_size: float,
    repeats: int,
    threshold_step: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    threshold_rows = []
    for name in DATASET_ORDER:
        for repeat_index, seed in enumerate(benchmark_seeds(repeats), start=1):
            train_df, valid_df = train_test_split(
                processed_frames[name],
                test_size=test_size,
                random_state=seed,
                stratify=processed_frames[name][TARGET_COL],
            )
            model = fit_catboost(train_df, features, categorical_cols, seed=seed)
            y_score = model.predict_proba(valid_df[features])[:, 1]
            threshold, best_f1 = best_f1_threshold(
                valid_df[TARGET_COL], y_score, threshold_step
            )
            for mode, selected_threshold in (
                ("default_0_5", 0.5),
                ("validation_f1_tuned", threshold),
            ):
                metrics = metric_from_scores(
                    f"{name}_repeat_{repeat_index}_{mode}",
                    len(train_df),
                    valid_df[TARGET_COL],
                    y_score,
                    selected_threshold,
                )
                metrics["dataset"] = name
                metrics["seed"] = seed
                metrics["repeat"] = repeat_index
                metrics["threshold_mode"] = mode
                rows.append(metrics)
            threshold_rows.append(
                {
                    "dataset": name,
                    "seed": seed,
                    "repeat": repeat_index,
                    "best_threshold": threshold,
                    "best_validation_f1": best_f1,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(threshold_rows)


def summarize_benchmark(benchmark_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "threshold",
    ]
    summary = (
        benchmark_df.groupby(["dataset", "threshold_mode"])[metric_cols]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in col if part) if isinstance(col, tuple) else col
        for col in summary.columns
    ]
    return summary


def save_logistic_regression_baseline(
    master_df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    test_size: float,
    threshold_step: float,
    output_dir: Path,
) -> pd.DataFrame:
    train_df, valid_df = train_test_split(
        master_df,
        test_size=test_size,
        random_state=SEED,
        stratify=master_df[TARGET_COL],
    )
    numeric_cols = [col for col in features if col not in set(categorical_cols)]
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_cols),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        sparse_threshold=0.0,
    )
    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )
    model.fit(train_df[features], train_df[TARGET_COL])
    y_score = model.predict_proba(valid_df[features])[:, 1]
    threshold, _ = best_f1_threshold(valid_df[TARGET_COL], y_score, threshold_step)

    rows = []
    for mode, selected_threshold in (
        ("default_0_5", 0.5),
        ("validation_f1_tuned", threshold),
    ):
        metrics = metric_from_scores(
            f"MASTER_logistic_regression_{mode}",
            len(train_df),
            valid_df[TARGET_COL],
            y_score,
            selected_threshold,
        )
        metrics["dataset"] = "MASTER"
        metrics["model"] = "LogisticRegression"
        metrics["threshold_mode"] = mode
        rows.append(metrics)
    baseline_df = pd.DataFrame(rows)
    baseline_df.to_csv(output_dir / "baseline_model_comparison.csv", index=False)
    return baseline_df


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def feature_group(col: str) -> str:
    if "_" not in col:
        return "OTHER"
    return col.split("_", 1)[0]


def save_feature_importance(
    model: CatBoostClassifier,
    train_df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    output_dir: Path,
) -> None:
    cat_indices = [features.index(col) for col in categorical_cols]
    pool = Pool(train_df[features], train_df[TARGET_COL], cat_features=cat_indices)
    importance = model.get_feature_importance(pool, type="FeatureImportance")
    importance_df = pd.DataFrame(
        {
            "feature": features,
            "importance": importance,
            "group": [feature_group(col) for col in features],
        }
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(output_dir / "master_feature_importance.csv", index=False)

    group_df = (
        importance_df.groupby("group", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    group_df.to_csv(output_dir / "master_feature_group_importance.csv", index=False)


def save_shap_importance(
    model: CatBoostClassifier,
    train_df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    output_dir: Path,
    sample_size: int = 1000,
) -> None:
    sample = train_df.sample(n=min(sample_size, len(train_df)), random_state=SEED)
    cat_indices = [features.index(col) for col in categorical_cols]
    pool = Pool(sample[features], sample[TARGET_COL], cat_features=cat_indices)
    shap_values = model.get_feature_importance(pool, type="ShapValues")[:, :-1]
    shap_df = pd.DataFrame(
        {
            "feature": features,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            "group": [feature_group(col) for col in features],
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(output_dir / "master_shap_importance.csv", index=False)

    group_df = (
        shap_df.groupby("group", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
    )
    group_df.to_csv(output_dir / "master_shap_group_importance.csv", index=False)


def write_markdown_summary(
    output_dir: Path,
    quality_rows: list[DatasetQuality],
    metric_rows: list[dict[str, float | int | str | None]],
    baseline_df: pd.DataFrame,
    benchmark_summary: pd.DataFrame,
    final_threshold: float,
    categorical_cols: list[str],
    indicator_cols: list[str],
) -> None:
    metrics_df = pd.DataFrame(metric_rows)
    lines = [
        "# Report-Aligned Run Summary",
        "",
        "## Preprocessing",
        "",
        f"- Excluded columns: `{ID_COL}`, `{TARGET_COL}`",
        f"- Categorical columns: {len(categorical_cols)}",
        f"- Numeric missing-indicator columns filled with 1.0: {len(indicator_cols)}",
        "- Other numeric missing values filled with 0.0",
        "- Categorical missing values filled with `NA`",
        "",
        "## Data Quality",
        "",
        "| Dataset | Rows | Label 0 | Label 1 | Missing feature rate | Duplicate Variant_ID rows |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in quality_rows:
        lines.append(
            f"| {row.dataset} | {row.rows} | {row.label_0} | {row.label_1} | "
            f"{row.missing_feature_rate:.2%} | {row.duplicate_variant_id_rows} |"
        )

    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "| Scope | Eval rows | Threshold | F1 | PR-AUC | ROC-AUC | Precision | Recall |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in metrics_df.to_dict("records"):
        lines.append(
            f"| {row['scope']} | {int(row['eval_rows'])} | "
            f"{row['threshold']:.2f} | "
            f"{row['f1']:.4f} | {row['pr_auc']:.4f} | {row['roc_auc']:.4f} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Logistic Regression Baseline",
            "",
            "| Scope | Threshold | F1 | PR-AUC | ROC-AUC | Precision | Recall |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in baseline_df.to_dict("records"):
        lines.append(
            f"| {row['scope']} | {row['threshold']:.2f} | "
            f"{row['f1']:.4f} | {row['pr_auc']:.4f} | {row['roc_auc']:.4f} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Repeated Benchmark Summary",
            "",
            "| Dataset | Mode | F1 mean | F1 std | PR-AUC mean | ROC-AUC mean | Threshold mean |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in benchmark_summary.to_dict("records"):
        lines.append(
            f"| {row['dataset']} | {row['threshold_mode']} | "
            f"{row['f1_mean']:.4f} | {row['f1_std']:.4f} | "
            f"{row['pr_auc_mean']:.4f} | {row['roc_auc_mean']:.4f} | "
            f"{row['threshold_mean']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Final Threshold",
            "",
            f"The default decision threshold remains `0.500`. A high-recall tuned threshold "
            f"of `{final_threshold:.3f}` is also exported for panel analysis. The tuned "
            "threshold is the median of repeated MASTER validation F1-optimal thresholds.",
            "",
            "## Protocol Note",
            "",
            "Gene-based validation from the project report cannot be reproduced with these "
            "anonymized files because no gene identifier is available. The pipeline uses "
            "stratified validation and external panel checks on rows that do not overlap "
            "with master by `Variant_ID`.",
            "",
        ]
    )
    (output_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_turkish_report_summary(
    output_dir: Path,
    quality_rows: list[DatasetQuality],
    metrics_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    benchmark_summary: pd.DataFrame,
    shap_feature_df: pd.DataFrame,
    shap_group_df: pd.DataFrame,
    tuned_threshold: float,
) -> None:
    master_default = benchmark_summary[
        (benchmark_summary["dataset"] == "MASTER")
        & (benchmark_summary["threshold_mode"] == "default_0_5")
    ].iloc[0]
    master_tuned = benchmark_summary[
        (benchmark_summary["dataset"] == "MASTER")
        & (benchmark_summary["threshold_mode"] == "validation_f1_tuned")
    ].iloc[0]
    panel_metrics = metrics_df[metrics_df["scope"].str.contains("external_no_master")]

    lines = [
        "# Teknofest Sağlıkta Yapay Zeka Teknik Özet",
        "",
        "## Uygulanan Hat",
        "",
        "Bu koşuda ön rapordaki sızıntı kontrollü tabular yaklaşım izlenmiştir. "
        "`Variant_ID` ve `Label` model girdisinden çıkarılmış, anonim özellik matrisi "
        "üzerinde CatBoost ana model olarak kullanılmıştır. Kategorik eksikler `NA`, "
        "sayısal eksikler `0.0`, eksiklik göstergesi gibi davranan binary sayısal "
        "kolonlar ise `1.0` ile doldurulmuştur.",
        "",
        "## Veri Kalitesi",
        "",
        "| Veri seti | Satır | Label 0 | Label 1 | Eksik feature oranı | Duplicate Variant_ID |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in quality_rows:
        lines.append(
            f"| {row.dataset} | {row.rows} | {row.label_0} | {row.label_1} | "
            f"{row.missing_feature_rate:.2%} | {row.duplicate_variant_id_rows} |"
        )

    lines.extend(
        [
            "",
            "## Ana Benchmark",
            "",
            "Gen bilgisi anonim dosyalarda bulunmadığı için ön rapordaki gen-bazlı ayrık "
            "doğrulama birebir uygulanamamıştır. Bunun yerine 10 tekrarlı stratified "
            "benchmark yapılmış, panel kontrollerinde master ile `Variant_ID` örtüşmesi "
            "olmayan satırlar ayrıca raporlanmıştır.",
            "",
            "| MASTER mod | F1 ort. | F1 std | PR-AUC ort. | ROC-AUC ort. | Eşik ort. |",
            "|---|---:|---:|---:|---:|---:|",
            f"| 0.5 eşik | {master_default['f1_mean']:.4f} | {master_default['f1_std']:.4f} | "
            f"{master_default['pr_auc_mean']:.4f} | {master_default['roc_auc_mean']:.4f} | "
            f"{master_default['threshold_mean']:.3f} |",
            f"| F1 tuned | {master_tuned['f1_mean']:.4f} | {master_tuned['f1_std']:.4f} | "
            f"{master_tuned['pr_auc_mean']:.4f} | {master_tuned['roc_auc_mean']:.4f} | "
            f"{master_tuned['threshold_mean']:.3f} |",
            "",
            "## Panel Kontrolü",
            "",
            "| Panel | Mod | Satır | F1 | PR-AUC | ROC-AUC | Precision | Recall |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in panel_metrics.to_dict("records"):
        mode = "0.5 eşik" if row["threshold_mode"] == "default_0_5" else "Recall tuned"
        lines.append(
            f"| {row['dataset']} | {mode} | {int(row['eval_rows'])} | "
            f"{row['f1']:.4f} | {row['pr_auc']:.4f} | {row['roc_auc']:.4f} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Taban Çizgisi",
            "",
            "Logistic Regression, aynı MASTER split üzerinde klasik tabular taban çizgisi "
            "olarak koşturulmuştur. Bu karşılaştırma CatBoost'un ana model olarak "
            "kalmasını destekler.",
            "",
            "| Model | Mod | F1 | PR-AUC | ROC-AUC | Precision | Recall |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in baseline_df.to_dict("records"):
        mode = "0.5 eşik" if row["threshold_mode"] == "default_0_5" else "F1 tuned"
        lines.append(
            f"| Logistic Regression | {mode} | {row['f1']:.4f} | "
            f"{row['pr_auc']:.4f} | {row['roc_auc']:.4f} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Açıklanabilirlik",
            "",
            "CatBoost SHAP değerleri 1000 örneklemli master alt kümesi üzerinde özetlenmiştir. "
            "Grup düzeyinde en yüksek katkı sırası aşağıdadır.",
            "",
            "| Grup | Ortalama mutlak SHAP toplamı |",
            "|---|---:|",
        ]
    )
    for row in shap_group_df.to_dict("records"):
        lines.append(f"| {row['group']} | {row['mean_abs_shap']:.4f} |")

    lines.extend(
        [
            "",
            "En etkili ilk özellikler:",
            "",
            "| Özellik | Grup | Ortalama mutlak SHAP |",
            "|---|---|---:|",
        ]
    )
    for row in shap_feature_df.head(12).to_dict("records"):
        lines.append(f"| {row['feature']} | {row['group']} | {row['mean_abs_shap']:.4f} |")

    lines.extend(
        [
            "",
            "## Karar Eşiği",
            "",
            f"Ana raporlama için `0.500` eşiği korunmuştur. Ek olarak `{tuned_threshold:.3f}` "
            "eşiği yüksek recall senaryosu için dışa aktarılmıştır. Bu eşik MASTER "
            "üzerindeki tekrarlı doğrulamalarda F1'i maksimize eden eşiklerin medyanıdır; "
            "panel çıktılarında iki karar da yer almaktadır.",
            "",
        ]
    )
    (output_dir / "teknik_ozet_tr.md").write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(args: argparse.Namespace) -> None:
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    processed_dir = output_dir / "processed"
    metrics_dir = output_dir / "metrics"
    model_dir = output_dir / "models"
    predictions_dir = output_dir / "predictions"

    files = discover_input_files(data_root)
    raw_frames = read_inputs(files)
    features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, features)
    numeric_cols = [col for col in features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)

    processed_frames = {
        name: preprocess_frame(df, features, categorical_cols, indicator_cols)
        for name, df in raw_frames.items()
    }

    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, df in processed_frames.items():
        df.to_csv(processed_dir / f"{name.lower()}_processed.csv", index=False)

    quality_rows = [
        quality_summary(name, files[name], raw_frames[name], features)
        for name in DATASET_ORDER
    ]
    quality_payload = [asdict(row) for row in quality_rows]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(quality_payload).to_csv(metrics_dir / "data_quality_summary.csv", index=False)

    schema_payload = {
        "id_column": ID_COL,
        "target_column": TARGET_COL,
        "feature_columns": features,
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "numeric_missing_indicator_columns": indicator_cols,
        "fill_values": {
            "categorical": "NA",
            "numeric": 0.0,
            "numeric_missing_indicator": 1.0,
        },
        "catboost_params": CATBOOST_PARAMS,
    }
    write_json(output_dir / "preprocessing_schema.json", schema_payload)

    benchmark_df, threshold_df = repeated_catboost_benchmark(
        processed_frames,
        features,
        categorical_cols,
        args.test_size,
        args.benchmark_repeats,
        args.threshold_step,
    )
    benchmark_summary = summarize_benchmark(benchmark_df)
    benchmark_df.to_csv(metrics_dir / "repeated_catboost_benchmark.csv", index=False)
    benchmark_summary.to_csv(metrics_dir / "repeated_catboost_summary.csv", index=False)
    threshold_df.to_csv(metrics_dir / "validation_thresholds.csv", index=False)
    baseline_df = save_logistic_regression_baseline(
        processed_frames["MASTER"],
        features,
        categorical_cols,
        args.test_size,
        args.threshold_step,
        metrics_dir,
    )

    master_thresholds = threshold_df.loc[
        threshold_df["dataset"] == "MASTER", "best_threshold"
    ]
    final_threshold = float(master_thresholds.median()) if not master_thresholds.empty else 0.5
    write_json(
        metrics_dir / "threshold_policy.json",
        {
            "final_tuned_threshold": final_threshold,
            "primary_threshold": 0.5,
            "intended_use": "default 0.5 for primary reporting, tuned threshold for high-recall analysis",
            "source": "median MASTER validation F1-optimal threshold",
            "benchmark_repeats": args.benchmark_repeats,
            "threshold_step": args.threshold_step,
        },
    )

    metric_rows = []
    validation_models = {}
    validation_prediction_frames = []
    for name in DATASET_ORDER:
        default_metrics, tuned_metrics, model, predictions, threshold = stratified_validation_metrics(
            name,
            processed_frames[name],
            features,
            categorical_cols,
            args.test_size,
            args.threshold_step,
        )
        default_metrics["dataset"] = name
        default_metrics["threshold_mode"] = "default_0_5"
        tuned_metrics["dataset"] = name
        tuned_metrics["threshold_mode"] = "validation_f1_tuned"
        metric_rows.extend([default_metrics, tuned_metrics])
        predictions["best_validation_threshold"] = threshold
        validation_prediction_frames.append(predictions)
        validation_models[name] = model

    master_full_model = fit_catboost(
        processed_frames["MASTER"],
        features,
        categorical_cols,
    )
    master_ids = set(processed_frames["MASTER"][ID_COL])
    panel_prediction_frames = []
    for name in ("KANSER", "PAH", "CFTR"):
        panel_df = processed_frames[name].copy()
        panel_df["master_overlap"] = panel_df[ID_COL].isin(master_ids)
        panel_predictions = prediction_frame(
            master_full_model,
            name,
            panel_df,
            features,
            final_threshold,
        )
        panel_predictions["master_overlap"] = panel_df["master_overlap"].to_numpy()
        panel_prediction_frames.append(panel_predictions)

        panel_external = panel_df[~panel_df["master_overlap"]].copy()
        if panel_external.empty:
            continue
        for mode, threshold in (
            ("default_0_5", 0.5),
            ("master_repeated_median_threshold", final_threshold),
        ):
            metrics = evaluate_model(
                master_full_model,
                f"{name}_external_no_master_variant_overlap_{mode}",
                len(processed_frames["MASTER"]),
                panel_external,
                features,
                threshold=threshold,
            )
            metrics["dataset"] = name
            metrics["threshold_mode"] = mode
            metric_rows.append(metrics)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(metrics_dir / "model_metrics.csv", index=False)
    write_json(metrics_dir / "model_metrics.json", metric_rows)
    write_json(metrics_dir / "data_quality_summary.json", quality_payload)

    predictions_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(validation_prediction_frames, ignore_index=True).to_csv(
        predictions_dir / "validation_predictions.csv", index=False
    )
    panel_predictions_df = pd.concat(panel_prediction_frames, ignore_index=True)
    panel_predictions_df.to_csv(predictions_dir / "panel_predictions_all.csv", index=False)
    panel_predictions_df[~panel_predictions_df["master_overlap"]].to_csv(
        predictions_dir / "panel_predictions_no_master_overlap.csv", index=False
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    master_full_model.save_model(str(model_dir / "catboost_master_full.cbm"))
    validation_models["MASTER"].save_model(str(model_dir / "catboost_master_validation.cbm"))
    save_feature_importance(
        master_full_model,
        processed_frames["MASTER"],
        features,
        categorical_cols,
        metrics_dir,
    )
    save_shap_importance(
        master_full_model,
        processed_frames["MASTER"],
        features,
        categorical_cols,
        metrics_dir,
    )
    shap_feature_df = pd.read_csv(metrics_dir / "master_shap_importance.csv")
    shap_group_df = pd.read_csv(metrics_dir / "master_shap_group_importance.csv")
    write_markdown_summary(
        output_dir,
        quality_rows,
        metric_rows,
        baseline_df,
        benchmark_summary,
        final_threshold,
        categorical_cols,
        indicator_cols,
    )
    write_turkish_report_summary(
        output_dir,
        quality_rows,
        metrics_df,
        baseline_df,
        benchmark_summary,
        shap_feature_df,
        shap_group_df,
        final_threshold,
    )

    print(f"Processed data: {processed_dir}")
    print(f"Metrics: {metrics_dir / 'model_metrics.csv'}")
    print(f"Repeated benchmark: {metrics_dir / 'repeated_catboost_summary.csv'}")
    print(f"Baseline comparison: {metrics_dir / 'baseline_model_comparison.csv'}")
    print(f"Predictions: {predictions_dir}")
    print(f"Run summary: {output_dir / 'run_summary.md'}")
    print(f"Turkish summary: {output_dir / 'teknik_ozet_tr.md'}")
    print(f"Master model: {model_dir / 'catboost_master_full.cbm'}")


if __name__ == "__main__":
    run_pipeline(parse_args())
