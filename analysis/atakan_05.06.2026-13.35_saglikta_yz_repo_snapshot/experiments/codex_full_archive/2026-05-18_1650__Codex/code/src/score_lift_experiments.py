from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from teknofest_report_pipeline import (
    CAT_PREFIXES,
    DATASET_ORDER,
    ID_COL,
    REPEAT_SEEDS,
    SEED,
    TARGET_COL,
    best_f1_threshold,
    discover_input_files,
    feature_columns,
    infer_categorical_columns,
    infer_missing_indicator_columns,
    labels_at_threshold,
    metric_from_scores,
    read_inputs,
)


PANEL_NAMES = ("KANSER", "PAH", "CFTR")


@dataclass(frozen=True)
class Candidate:
    name: str
    missing_strategy: str
    params: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run score-lift experiments without changing the main pipeline."
    )
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/experiments"), type=Path)
    parser.add_argument("--test-size", default=0.20, type=float)
    parser.add_argument("--threshold-step", default=0.01, type=float)
    parser.add_argument("--top-k", default=6, type=int, help="Top candidates for ensemble checks.")
    return parser.parse_args()


def can_be_numeric(series_list) -> bool:
    for series in series_list:
        non_null = series.dropna()
        if non_null.empty:
            continue
        numeric = pd.to_numeric(non_null, errors="coerce")
        if numeric.isna().any():
            return False
    return True


def preprocess_strategy(
    df: pd.DataFrame,
    features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    missing_flag_cols: set[str],
    strategy: str,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    categorical = set(categorical_cols)
    indicators = set(indicator_cols)
    columns: dict[str, Any] = {ID_COL: df[ID_COL].astype(str)}
    output_features: list[str] = []
    output_cats: list[str] = []

    for col in features:
        output_features.append(col)
        if col in categorical:
            values = df[col].astype("string").fillna("NA")
            values = values.replace({"": "NA", "<NA>": "NA"})
            columns[col] = values.astype(str)
            output_cats.append(col)
        else:
            raw_numeric = pd.to_numeric(df[col], errors="coerce")
            if strategy in {"report_fill", "zero_plus_missing_flags"}:
                fill_value = 1.0 if col in indicators else 0.0
                columns[col] = raw_numeric.fillna(fill_value).astype(float)
            elif strategy in {"catboost_nan", "nan_plus_missing_flags"}:
                columns[col] = raw_numeric.astype(float)
            else:
                raise ValueError(f"Unknown missing strategy: {strategy}")

            if strategy in {"zero_plus_missing_flags", "nan_plus_missing_flags"} and col in missing_flag_cols:
                flag_col = f"{col}__missing"
                output_features.append(flag_col)
                columns[flag_col] = raw_numeric.isna().astype(float)

    columns[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="raise").astype(int)
    return pd.DataFrame(columns, index=df.index), output_features, output_cats


def build_frames(
    raw_frames: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    indicator_cols: list[str],
    strategy: str,
) -> tuple[dict[str, pd.DataFrame], list[str], list[str]]:
    processed = {}
    final_features: list[str] | None = None
    final_cats: list[str] | None = None
    numeric_cols = [col for col in features if col not in set(categorical_cols)]
    missing_flag_cols = {
        col for col in numeric_cols if any(raw_frames[name][col].isna().any() for name in DATASET_ORDER)
    }
    for name in DATASET_ORDER:
        frame, current_features, current_cats = preprocess_strategy(
            raw_frames[name],
            features,
            categorical_cols,
            indicator_cols,
            missing_flag_cols,
            strategy,
        )
        processed[name] = frame
        if final_features is None:
            final_features = current_features
            final_cats = current_cats
        elif current_features != final_features:
            raise ValueError(f"Feature mismatch for strategy {strategy} on {name}")
    return processed, final_features or [], final_cats or []


def catboost_params(config: dict[str, Any], seed: int) -> dict[str, Any]:
    params = {
        "loss_function": "Logloss",
        "eval_metric": "F1",
        "auto_class_weights": "Balanced",
        "random_seed": seed,
        "verbose": False,
        "allow_writing_files": False,
    }
    params.update(config)
    return params


def fit_catboost(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None,
    features: list[str],
    categorical_cols: list[str],
    params: dict[str, Any],
    seed: int,
) -> CatBoostClassifier:
    cat_indices = [features.index(col) for col in categorical_cols]
    model = CatBoostClassifier(**catboost_params(params, seed))
    fit_kwargs: dict[str, Any] = {"cat_features": cat_indices}
    if valid_df is not None:
        fit_kwargs["eval_set"] = (valid_df[features], valid_df[TARGET_COL])
        fit_kwargs["early_stopping_rounds"] = 80
        fit_kwargs["use_best_model"] = True
    model.fit(train_df[features], train_df[TARGET_COL], **fit_kwargs)
    return model


def score_block(
    candidate: str,
    dataset: str,
    scope: str,
    threshold_mode: str,
    train_rows: int,
    y_true: pd.Series,
    y_score: np.ndarray,
    threshold: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = metric_from_scores(scope, train_rows, y_true, y_score, threshold)
    row["candidate"] = candidate
    row["dataset"] = dataset
    row["threshold_mode"] = threshold_mode
    if extra:
        row.update(extra)
    return row


def evaluate_catboost_candidate(
    candidate: Candidate,
    frames: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    test_size: float,
    threshold_step: float,
) -> tuple[list[dict[str, Any]], float]:
    master = frames["MASTER"]
    train_df, valid_df = train_test_split(
        master,
        test_size=test_size,
        random_state=SEED,
        stratify=master[TARGET_COL],
    )
    model = fit_catboost(
        train_df,
        valid_df,
        features,
        categorical_cols,
        candidate.params,
        seed=SEED,
    )
    valid_score = model.predict_proba(valid_df[features])[:, 1]
    tuned_threshold, _ = best_f1_threshold(valid_df[TARGET_COL], valid_score, threshold_step)

    rows = [
        score_block(
            candidate.name,
            "MASTER",
            "master_validation_default",
            "default_0_5",
            len(train_df),
            valid_df[TARGET_COL],
            valid_score,
            0.5,
            {"missing_strategy": candidate.missing_strategy, "model_type": "CatBoost"},
        ),
        score_block(
            candidate.name,
            "MASTER",
            "master_validation_tuned",
            "validation_f1_tuned",
            len(train_df),
            valid_df[TARGET_COL],
            valid_score,
            tuned_threshold,
            {"missing_strategy": candidate.missing_strategy, "model_type": "CatBoost"},
        ),
    ]

    full_model = fit_catboost(
        master,
        None,
        features,
        categorical_cols,
        candidate.params,
        seed=SEED,
    )
    master_ids = set(master[ID_COL])
    for panel in PANEL_NAMES:
        panel_external = frames[panel][~frames[panel][ID_COL].isin(master_ids)].copy()
        panel_score = full_model.predict_proba(panel_external[features])[:, 1]
        rows.append(
            score_block(
                candidate.name,
                panel,
                "panel_external_default",
                "default_0_5",
                len(master),
                panel_external[TARGET_COL],
                panel_score,
                0.5,
                {"missing_strategy": candidate.missing_strategy, "model_type": "CatBoost"},
            )
        )
        rows.append(
            score_block(
                candidate.name,
                panel,
                "panel_external_master_tuned",
                "master_validation_f1_tuned",
                len(master),
                panel_external[TARGET_COL],
                panel_score,
                tuned_threshold,
                {"missing_strategy": candidate.missing_strategy, "model_type": "CatBoost"},
            )
        )
    return rows, tuned_threshold


def summarize_candidates(results_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for candidate, group in results_df.groupby("candidate"):
        master_default = group[
            (group["dataset"] == "MASTER") & (group["threshold_mode"] == "default_0_5")
        ]["f1"].mean()
        master_tuned = group[
            (group["dataset"] == "MASTER") & (group["threshold_mode"] == "validation_f1_tuned")
        ]["f1"].mean()
        panel_default = group[
            (group["dataset"].isin(PANEL_NAMES))
            & (group["threshold_mode"] == "default_0_5")
        ]["f1"].mean()
        panel_tuned = group[
            (group["dataset"].isin(PANEL_NAMES))
            & (group["threshold_mode"] != "default_0_5")
        ]["f1"].mean()
        rows.append(
            {
                "candidate": candidate,
                "model_type": group["model_type"].iloc[0],
                "missing_strategy": group["missing_strategy"].iloc[0],
                "master_default_f1": master_default,
                "master_tuned_f1": master_tuned,
                "panel_default_mean_f1": panel_default,
                "panel_tuned_mean_f1": panel_tuned,
                "objective": 0.50 * master_tuned + 0.50 * panel_default,
            }
        )
    return pd.DataFrame(rows).sort_values("objective", ascending=False)


def panel_threshold_table(results_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for candidate, group in results_df.groupby("candidate"):
        for panel in PANEL_NAMES:
            panel_rows = group[(group["dataset"] == panel) & (group["scope"].str.contains("panel"))]
            best = panel_rows.sort_values("f1", ascending=False).head(1)
            if best.empty:
                continue
            record = best.iloc[0].to_dict()
            rows.append(
                {
                    "candidate": candidate,
                    "panel": panel,
                    "best_panel_threshold_mode": record["threshold_mode"],
                    "best_panel_threshold": record["threshold"],
                    "best_panel_f1": record["f1"],
                    "best_panel_precision": record["precision"],
                    "best_panel_recall": record["recall"],
                }
            )
    return pd.DataFrame(rows)


def train_seed_ensemble_scores(
    candidate: Candidate,
    frames: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    test_size: float,
    threshold_step: float,
    seeds: list[int],
) -> list[dict[str, Any]]:
    master = frames["MASTER"]
    train_df, valid_df = train_test_split(
        master,
        test_size=test_size,
        random_state=SEED,
        stratify=master[TARGET_COL],
    )
    valid_scores = []
    panel_scores: dict[str, list[np.ndarray]] = {panel: [] for panel in PANEL_NAMES}
    master_ids = set(master[ID_COL])
    panel_external = {
        panel: frames[panel][~frames[panel][ID_COL].isin(master_ids)].copy()
        for panel in PANEL_NAMES
    }
    for seed in seeds:
        model = fit_catboost(
            train_df,
            valid_df,
            features,
            categorical_cols,
            candidate.params,
            seed=seed,
        )
        valid_scores.append(model.predict_proba(valid_df[features])[:, 1])
        full_model = fit_catboost(
            master,
            None,
            features,
            categorical_cols,
            candidate.params,
            seed=seed,
        )
        for panel in PANEL_NAMES:
            panel_scores[panel].append(
                full_model.predict_proba(panel_external[panel][features])[:, 1]
            )

    valid_mean = np.mean(valid_scores, axis=0)
    tuned_threshold, _ = best_f1_threshold(valid_df[TARGET_COL], valid_mean, threshold_step)
    rows = [
        score_block(
            f"{candidate.name}__seed_ensemble",
            "MASTER",
            "master_validation_ensemble_default",
            "default_0_5",
            len(train_df),
            valid_df[TARGET_COL],
            valid_mean,
            0.5,
            {
                "missing_strategy": candidate.missing_strategy,
                "model_type": "CatBoostSeedEnsemble",
                "ensemble_size": len(seeds),
            },
        ),
        score_block(
            f"{candidate.name}__seed_ensemble",
            "MASTER",
            "master_validation_ensemble_tuned",
            "validation_f1_tuned",
            len(train_df),
            valid_df[TARGET_COL],
            valid_mean,
            tuned_threshold,
            {
                "missing_strategy": candidate.missing_strategy,
                "model_type": "CatBoostSeedEnsemble",
                "ensemble_size": len(seeds),
            },
        ),
    ]
    for panel in PANEL_NAMES:
        score = np.mean(panel_scores[panel], axis=0)
        rows.append(
            score_block(
                f"{candidate.name}__seed_ensemble",
                panel,
                "panel_external_ensemble_default",
                "default_0_5",
                len(master),
                panel_external[panel][TARGET_COL],
                score,
                0.5,
                {
                    "missing_strategy": candidate.missing_strategy,
                    "model_type": "CatBoostSeedEnsemble",
                    "ensemble_size": len(seeds),
                },
            )
        )
        rows.append(
            score_block(
                f"{candidate.name}__seed_ensemble",
                panel,
                "panel_external_ensemble_master_tuned",
                "master_validation_f1_tuned",
                len(master),
                panel_external[panel][TARGET_COL],
                score,
                tuned_threshold,
                {
                    "missing_strategy": candidate.missing_strategy,
                    "model_type": "CatBoostSeedEnsemble",
                    "ensemble_size": len(seeds),
                },
            )
        )
    return rows


def sklearn_baseline_scores(
    name: str,
    estimator: Any,
    frames: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    test_size: float,
    threshold_step: float,
) -> list[dict[str, Any]]:
    master = frames["MASTER"]
    train_df, valid_df = train_test_split(
        master,
        test_size=test_size,
        random_state=SEED,
        stratify=master[TARGET_COL],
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
    model = Pipeline([("preprocess", preprocessor), ("model", estimator)])
    model.fit(train_df[features], train_df[TARGET_COL])
    valid_score = model.predict_proba(valid_df[features])[:, 1]
    threshold, _ = best_f1_threshold(valid_df[TARGET_COL], valid_score, threshold_step)
    rows = [
        score_block(
            name,
            "MASTER",
            "master_validation_default",
            "default_0_5",
            len(train_df),
            valid_df[TARGET_COL],
            valid_score,
            0.5,
            {"missing_strategy": "report_fill", "model_type": name},
        ),
        score_block(
            name,
            "MASTER",
            "master_validation_tuned",
            "validation_f1_tuned",
            len(train_df),
            valid_df[TARGET_COL],
            valid_score,
            threshold,
            {"missing_strategy": "report_fill", "model_type": name},
        ),
    ]
    model.fit(master[features], master[TARGET_COL])
    master_ids = set(master[ID_COL])
    for panel in PANEL_NAMES:
        panel_external = frames[panel][~frames[panel][ID_COL].isin(master_ids)].copy()
        panel_score = model.predict_proba(panel_external[features])[:, 1]
        rows.append(
            score_block(
                name,
                panel,
                "panel_external_default",
                "default_0_5",
                len(master),
                panel_external[TARGET_COL],
                panel_score,
                0.5,
                {"missing_strategy": "report_fill", "model_type": name},
            )
        )
        rows.append(
            score_block(
                name,
                panel,
                "panel_external_master_tuned",
                "master_validation_f1_tuned",
                len(master),
                panel_external[TARGET_COL],
                panel_score,
                threshold,
                {"missing_strategy": "report_fill", "model_type": name},
            )
        )
    return rows


def feature_selection_candidates(
    base_candidate: Candidate,
    base_frames: dict[str, pd.DataFrame],
    base_features: list[str],
    base_cats: list[str],
    output_dir: Path,
    test_size: float,
    threshold_step: float,
) -> list[dict[str, Any]]:
    importance_path = Path("outputs/metrics/master_shap_importance.csv")
    if not importance_path.exists():
        return []
    importance = pd.read_csv(importance_path)
    rows = []
    for top_n in (50, 100, 200):
        selected = [f for f in importance["feature"].head(top_n).tolist() if f in base_features]
        selected_cats = [c for c in base_cats if c in selected]
        candidate = Candidate(
            name=f"{base_candidate.name}__top_{top_n}_shap_features",
            missing_strategy=base_candidate.missing_strategy,
            params=base_candidate.params,
        )
        candidate_rows, _ = evaluate_catboost_candidate(
            candidate,
            base_frames,
            selected,
            selected_cats,
            test_size,
            threshold_step,
        )
        for row in candidate_rows:
            row["feature_count"] = len(selected)
        rows.extend(candidate_rows)
    return rows


def write_experiment_summary(
    output_dir: Path,
    candidate_summary: pd.DataFrame,
    panel_thresholds: pd.DataFrame,
    all_results: pd.DataFrame,
) -> None:
    best = candidate_summary.iloc[0]
    baseline = candidate_summary[candidate_summary["candidate"] == "report_default"]
    baseline_text = ""
    if not baseline.empty:
        base = baseline.iloc[0]
        baseline_text = (
            f"Baseline `report_default` objective `{base['objective']:.4f}`, "
            f"MASTER tuned F1 `{base['master_tuned_f1']:.4f}`, panel default mean F1 "
            f"`{base['panel_default_mean_f1']:.4f}`."
        )

    lines = [
        "# Score Lift Deney Özeti",
        "",
        "Bu dosya ana pipeline'ı değiştirmeden yapılan skor yükseltme denemelerini özetler.",
        "",
        "## En İyi Aday",
        "",
        f"- Aday: `{best['candidate']}`",
        f"- Model: `{best['model_type']}`",
        f"- Missing strategy: `{best['missing_strategy']}`",
        f"- Objective: `{best['objective']:.4f}`",
        f"- MASTER tuned F1: `{best['master_tuned_f1']:.4f}`",
        f"- Panel default mean F1: `{best['panel_default_mean_f1']:.4f}`",
        "",
        baseline_text,
        "",
        "## İlk 12 Aday",
        "",
        "| Aday | Model | Missing | MASTER tuned F1 | Panel 0.5 mean F1 | Objective |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in candidate_summary.head(12).to_dict("records"):
        lines.append(
            f"| {row['candidate']} | {row['model_type']} | {row['missing_strategy']} | "
            f"{row['master_tuned_f1']:.4f} | {row['panel_default_mean_f1']:.4f} | "
            f"{row['objective']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Panel Bazlı En İyi Eşikler",
            "",
            "| Aday | Panel | Eşik modu | Eşik | F1 | Precision | Recall |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    top_candidates = set(candidate_summary.head(6)["candidate"])
    for row in panel_thresholds[panel_thresholds["candidate"].isin(top_candidates)].to_dict("records"):
        lines.append(
            f"| {row['candidate']} | {row['panel']} | {row['best_panel_threshold_mode']} | "
            f"{row['best_panel_threshold']:.3f} | {row['best_panel_f1']:.4f} | "
            f"{row['best_panel_precision']:.4f} | {row['best_panel_recall']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Not",
            "",
            "Panel no-overlap skorları model seçiminde yardımcı sinyal olarak kullanılmalı. "
            "Gen kolonu olmadığı için gerçek gen-bazlı validasyon hâlâ uygulanamıyor.",
            "",
        ]
    )
    (output_dir / "score_lift_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_frames = read_inputs(discover_input_files(args.data_root.resolve()))
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [c for c in base_features if c not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)

    params_grid = [
        ("report_default", {"iterations": 300, "depth": 6, "learning_rate": 0.05}),
        ("longer_depth6", {"iterations": 900, "depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 3}),
        ("regularized_depth5", {"iterations": 1000, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 8, "random_strength": 1.5}),
        ("shallow_depth4", {"iterations": 900, "depth": 4, "learning_rate": 0.04, "l2_leaf_reg": 6}),
        ("depth7_slow", {"iterations": 700, "depth": 7, "learning_rate": 0.03, "l2_leaf_reg": 6}),
        ("fast_depth5", {"iterations": 500, "depth": 5, "learning_rate": 0.07, "l2_leaf_reg": 4}),
    ]
    missing_strategies = [
        "report_fill",
        "catboost_nan",
        "zero_plus_missing_flags",
        "nan_plus_missing_flags",
    ]

    processed_cache: dict[str, tuple[dict[str, pd.DataFrame], list[str], list[str]]] = {}
    all_rows: list[dict[str, Any]] = []
    threshold_records: list[dict[str, Any]] = []
    candidates: list[Candidate] = []

    for strategy in missing_strategies:
        processed_cache[strategy] = build_frames(
            raw_frames,
            base_features,
            categorical_cols,
            indicator_cols,
            strategy,
        )
        frames, features, cats = processed_cache[strategy]
        for config_name, params in params_grid:
            candidate = Candidate(
                name=f"{config_name}__{strategy}",
                missing_strategy=strategy,
                params=params,
            )
            if config_name == "report_default" and strategy == "report_fill":
                candidate = Candidate("report_default", strategy, params)
            candidates.append(candidate)
            rows, threshold = evaluate_catboost_candidate(
                candidate,
                frames,
                features,
                cats,
                args.test_size,
                args.threshold_step,
            )
            all_rows.extend(rows)
            threshold_records.append(
                {
                    "candidate": candidate.name,
                    "missing_strategy": strategy,
                    "master_validation_tuned_threshold": threshold,
                }
            )

    report_frames, report_features, report_cats = processed_cache["report_fill"]
    sklearn_rows = []
    sklearn_rows.extend(
        sklearn_baseline_scores(
            "LogisticRegression",
            LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED),
            report_frames,
            report_features,
            report_cats,
            args.test_size,
            args.threshold_step,
        )
    )
    sklearn_rows.extend(
        sklearn_baseline_scores(
            "ExtraTrees",
            ExtraTreesClassifier(
                n_estimators=700,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
                min_samples_leaf=2,
            ),
            report_frames,
            report_features,
            report_cats,
            args.test_size,
            args.threshold_step,
        )
    )
    all_rows.extend(sklearn_rows)

    first_results = pd.DataFrame(all_rows)
    first_summary = summarize_candidates(first_results)
    top_catboost_names = [
        name for name in first_summary["candidate"].tolist()
        if first_results[first_results["candidate"] == name]["model_type"].iloc[0] == "CatBoost"
    ][: args.top_k]

    ensemble_rows = []
    for candidate in candidates:
        if candidate.name not in top_catboost_names:
            continue
        frames, features, cats = processed_cache[candidate.missing_strategy]
        ensemble_rows.extend(
            train_seed_ensemble_scores(
                candidate,
                frames,
                features,
                cats,
                args.test_size,
                args.threshold_step,
                list(REPEAT_SEEDS[:5]),
            )
        )
    all_rows.extend(ensemble_rows)

    best_single_cat = next(
        c for c in candidates if c.name == top_catboost_names[0]
    )
    base_for_feature_selection = Candidate(
        name=best_single_cat.name,
        missing_strategy=best_single_cat.missing_strategy,
        params=best_single_cat.params,
    )
    fs_frames, fs_features, fs_cats = processed_cache[best_single_cat.missing_strategy]
    all_rows.extend(
        feature_selection_candidates(
            base_for_feature_selection,
            fs_frames,
            fs_features,
            fs_cats,
            output_dir,
            args.test_size,
            args.threshold_step,
        )
    )

    results_df = pd.DataFrame(all_rows)
    candidate_summary = summarize_candidates(results_df)
    panel_thresholds = panel_threshold_table(results_df)
    thresholds_df = pd.DataFrame(threshold_records)

    results_df.to_csv(output_dir / "score_lift_experiment_results.csv", index=False)
    candidate_summary.to_csv(output_dir / "score_lift_candidate_summary.csv", index=False)
    panel_thresholds.to_csv(output_dir / "panel_threshold_recommendations.csv", index=False)
    thresholds_df.to_csv(output_dir / "master_validation_thresholds.csv", index=False)
    write_experiment_summary(output_dir, candidate_summary, panel_thresholds, results_df)

    print(f"Experiment results: {output_dir / 'score_lift_experiment_results.csv'}")
    print(f"Candidate summary: {output_dir / 'score_lift_candidate_summary.csv'}")
    print(f"Summary: {output_dir / 'score_lift_summary.md'}")
    print(
        json.dumps(
            candidate_summary.head(5).to_dict("records"),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
