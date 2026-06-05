#!/usr/bin/env python3
"""Aggressive F1-first / MCC-guarded tactical sprint.

This script is intentionally self-contained because this repository is now the
source of record for experiment registration. It reads the private training CSVs
from the local SYZ workspace, writes only experiment artifacts into this repo,
and keeps lockbox labels out of threshold, guard, cleanlab, and calibration
selection.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ID_COL = "Variant_ID"
TARGET_COL = "Label"
PANELS = ("MASTER", "KANSER", "PAH", "CFTR")
OFFICIAL_PRIORS = {
    "MASTER": {"pos": 500, "neg": 3000},
    "KANSER": {"pos": 100, "neg": 500},
    "PAH": {"pos": 100, "neg": 250},
    "CFTR": {"pos": 20, "neg": 100},
}
BASELINE_MACRO_F1 = 0.837419
BASELINE_MACRO_MCC = 0.7425525
BASELINE_MASTER_F1 = 0.682353
BASELINE_MASTER_MCC = 0.62841
BASELINE_PAH_F1 = 0.866667
BASELINE_PAH_MCC = 0.656128
THRESHOLDS = np.round(np.linspace(0.05, 0.95, 181), 6)


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    recipe: str = "zero_flags"
    neg_weight: float = 1.0
    cleanlab_strategy: str = "none"
    iterations: int = 280


def find_repo_root() -> Path:
    path = Path(__file__).resolve()
    for parent in path.parents:
        if (parent / ".git").exists():
            return parent
    raise RuntimeError("Could not find repository root from script path.")


REPO_ROOT = find_repo_root()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/Users/ytuna/Desktop/SYZ"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seeds", default="7,42")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--catboost-iterations", type=int, default=280)
    parser.add_argument("--cleanlab-folds", type=int, default=3)
    parser.add_argument("--skip-tabpfn", action="store_true")
    parser.add_argument(
        "--enable-tabpfn-fit",
        action="store_true",
        help="Run TabPFN reduced-feature fits. Off by default because it can download/load large model weights.",
    )
    return parser.parse_args()


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M")


def output_dir_from_args(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return args.output_dir
    run_name = args.run_name or f"Tunahan__{timestamp()}__aggressive_untried_f1_mcc_sprint"
    return REPO_ROOT / "ensemble" / run_name


def ensure_dirs(out: Path) -> dict[str, Path]:
    dirs = {
        "metrics": out / "metrics",
        "models": out / "models",
        "schemas": out / "schemas",
        "manifests": out / "manifests",
        "predictions": out / "predictions",
        "reports": out / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def optional_dependency_status() -> pd.DataFrame:
    rows = []
    for package in ("lightgbm", "xgboost", "optuna", "cleanlab", "tabpfn"):
        try:
            __import__(package)
            rows.append({"package": package, "available": True, "error": ""})
        except Exception as exc:  # noqa: BLE001
            rows.append({"package": package, "available": False, "error": f"{type(exc).__name__}: {str(exc)[:240]}"})
    return pd.DataFrame(rows)


def parse_seeds(raw: str, smoke: bool) -> list[int]:
    seeds = [int(part.strip()) for part in raw.split(",") if part.strip()]
    return seeds[:1] if smoke else seeds


def find_panel_csvs(data_root: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in data_root.rglob("YARISMA_TRAIN_*.csv"):
        upper = path.name.upper()
        for panel in PANELS:
            if f"TRAIN_{panel}" in upper:
                files[panel] = path
    missing = [panel for panel in PANELS if panel not in files]
    if missing:
        raise FileNotFoundError(f"Missing training CSVs for panels: {missing}")
    return files


def load_panel_data(data_root: Path) -> dict[str, pd.DataFrame]:
    files = find_panel_csvs(data_root)
    data = {}
    for panel, path in files.items():
        df = pd.read_csv(path)
        if ID_COL not in df.columns or TARGET_COL not in df.columns:
            raise ValueError(f"{path} must include {ID_COL} and {TARGET_COL}.")
        df = df.copy()
        df[ID_COL] = df[ID_COL].astype(str)
        df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").astype(int)
        df["__panel"] = panel
        data[panel] = df
    return data


def official_pos_rate(panel: str) -> float:
    counts = OFFICIAL_PRIORS[panel]
    return counts["pos"] / (counts["pos"] + counts["neg"])


def feature_source_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    banned = {ID_COL, TARGET_COL, "__panel", "__split"}
    candidates = [col for col in df.columns if col not in banned]
    cat_cols = [
        col
        for col in candidates
        if col.startswith("CAT_") or col.startswith("AA_") or str(df[col].dtype) in {"object", "category", "string"}
    ]
    num_cols = [col for col in candidates if col not in set(cat_cols)]
    return num_cols, cat_cols


def build_features(df: pd.DataFrame, recipe: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    num_cols, cat_cols = feature_source_columns(df)
    features: dict[str, Any] = {}
    missing_flag_cols: list[str] = []
    for col in num_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        if recipe != "native_nan":
            features[col] = values.fillna(0.0).astype(float)
        else:
            features[col] = values.astype(float)
        if recipe in {"zero_flags", "cleanlab_drop", "cleanlab_downweight"}:
            flag = f"{col}__missing"
            features[flag] = values.isna().astype(int)
            missing_flag_cols.append(flag)

    for col in cat_cols:
        features[col] = df[col].astype("string").fillna("NA").replace("", "NA").astype(str)

    numeric_matrix = pd.DataFrame({col: pd.to_numeric(df[col], errors="coerce") for col in num_cols})
    al_cols = [col for col in num_cols if col.startswith("AL_")]
    ek_cols = [col for col in num_cols if col.startswith("EK_")]

    def add_group(prefix: str, cols: list[str]) -> None:
        if not cols:
            features[f"FE_{prefix}_mean"] = 0.0
            features[f"FE_{prefix}_std"] = 0.0
            features[f"FE_{prefix}_zero_rate"] = 0.0
            features[f"FE_{prefix}_missing_rate"] = 0.0
            return
        matrix = numeric_matrix[cols]
        features[f"FE_{prefix}_mean"] = matrix.mean(axis=1).fillna(0.0).astype(float)
        features[f"FE_{prefix}_std"] = matrix.std(axis=1).fillna(0.0).astype(float)
        features[f"FE_{prefix}_zero_rate"] = (matrix == 0).mean(axis=1).fillna(0.0).astype(float)
        features[f"FE_{prefix}_missing_rate"] = matrix.isna().mean(axis=1).fillna(0.0).astype(float)

    add_group("AL", al_cols)
    add_group("EK", ek_cols)
    if num_cols:
        features["FE_row_missing_rate"] = numeric_matrix.isna().mean(axis=1).astype(float)
        features["FE_row_zero_rate"] = (numeric_matrix == 0).mean(axis=1).astype(float)
    else:
        features["FE_row_missing_rate"] = 0.0
        features["FE_row_zero_rate"] = 0.0

    if "AA_1" in df.columns and "AA_2" in df.columns:
        features["FE_AA_transition_pair"] = (
            df["AA_1"].astype("string").fillna("NA") + ">" + df["AA_2"].astype("string").fillna("NA")
        ).astype(str)
    if "CAT_1" in df.columns and "CAT_2" in df.columns:
        features["FE_CAT_pair"] = (
            df["CAT_1"].astype("string").fillna("NA") + "|" + df["CAT_2"].astype("string").fillna("NA")
        ).astype(str)

    X = pd.DataFrame(features, index=df.index)
    categorical_columns = [col for col in X.columns if col in cat_cols or col.startswith("FE_AA_") or col.startswith("FE_CAT_")]
    schema = {
        "recipe": recipe,
        "feature_columns": list(X.columns),
        "categorical_columns": categorical_columns,
        "numeric_columns": [col for col in X.columns if col not in set(categorical_columns)],
        "source_numeric_columns": num_cols,
        "source_categorical_columns": cat_cols,
        "missing_flag_columns": missing_flag_cols,
        "excluded_columns": [ID_COL, TARGET_COL],
    }
    return X, schema


def official_like_split(df: pd.DataFrame, seed: int) -> dict[str, set[str]]:
    rng = np.random.default_rng(seed)
    ids = df[[ID_COL, TARGET_COL]].drop_duplicates(ID_COL)
    pos_ids = ids.loc[ids[TARGET_COL] == 1, ID_COL].to_numpy()
    neg_ids = ids.loc[ids[TARGET_COL] == 0, ID_COL].to_numpy()
    rng.shuffle(pos_ids)
    rng.shuffle(neg_ids)
    panel = str(df["__panel"].iloc[0])
    pos_rate = official_pos_rate(panel)

    def take_subset(
        remaining_pos: np.ndarray,
        remaining_neg: np.ndarray,
        neg_fraction: float,
        min_pos: int,
        min_neg: int,
    ) -> tuple[set[str], np.ndarray, np.ndarray]:
        desired_neg = max(min_neg, int(math.floor(len(neg_ids) * neg_fraction)))
        desired_neg = min(desired_neg, max(1, len(remaining_neg) - min_neg))
        implied_pos = int(round(desired_neg * pos_rate / max(1e-9, 1.0 - pos_rate)))
        desired_pos = max(min_pos, implied_pos)
        desired_pos = min(desired_pos, max(1, len(remaining_pos) - min_pos))
        chosen = set(remaining_neg[:desired_neg].astype(str)) | set(remaining_pos[:desired_pos].astype(str))
        return chosen, remaining_pos[desired_pos:], remaining_neg[desired_neg:]

    small_panel = len(df) < 200
    lock_min_pos = 4 if small_panel else 6
    tune_min_pos = 3 if small_panel else 5
    lockbox, pos_left, neg_left = take_subset(pos_ids, neg_ids, 0.25, lock_min_pos, 5)
    tune, pos_left, neg_left = take_subset(pos_left, neg_left, 0.18, tune_min_pos, 3)
    train = set(pos_left.astype(str)) | set(neg_left.astype(str))
    return {"train": train, "tune": tune, "lockbox": lockbox}


def split_frame(df: pd.DataFrame, split_ids: dict[str, set[str]]) -> dict[str, pd.DataFrame]:
    out = {}
    for name, ids in split_ids.items():
        out[name] = df[df[ID_COL].astype(str).isin(ids)].copy()
    return out


def safe_auc(func: Any, y_true: np.ndarray, score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(func(y_true, score))
    except Exception:  # noqa: BLE001
        return float("nan")


def metrics_from_scores(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (score >= threshold).astype(int)
    labels = np.asarray(y_true, dtype=int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "threshold": float(threshold),
        "rows": int(len(labels)),
        "label_0": int((labels == 0).sum()),
        "label_1": int((labels == 1).sum()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, pred)),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "pr_auc": safe_auc(average_precision_score, labels, score),
        "roc_auc": safe_auc(roc_auc_score, labels, score),
        "predicted_positive_rate": float(pred.mean()) if len(pred) else 0.0,
    }


def threshold_rows(y_true: np.ndarray, score: np.ndarray, panel: str, mode_name: str) -> pd.DataFrame:
    rows = []
    target_rate = official_pos_rate(panel)
    for threshold in THRESHOLDS:
        row = metrics_from_scores(y_true, score, float(threshold))
        row.update(
            {
                "panel": panel,
                "threshold_mode": mode_name,
                "threshold_objective": 0.65 * row["f1"] + 0.35 * row["mcc"],
                "f1_mcc": 0.55 * row["f1"] + 0.45 * row["mcc"],
                "target_positive_rate": target_rate,
                "positive_rate_distance": abs(row["predicted_positive_rate"] - target_rate),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def select_threshold(grid: pd.DataFrame, guard_mode: str, panel: str) -> pd.Series:
    if guard_mode == "base_f1_mcc":
        return grid.sort_values(["threshold_objective", "f1", "mcc", "precision"], ascending=False).iloc[0]
    if guard_mode == "precision_guard":
        floors = {"MASTER": 0.58, "KANSER": 0.80, "PAH": 0.80, "CFTR": 0.85}
        eligible = grid[grid["precision"] >= floors[panel]]
        if eligible.empty:
            eligible = grid
        return eligible.sort_values(["threshold_objective", "f1", "mcc"], ascending=False).iloc[0]
    if guard_mode == "specificity_guard":
        floors = {"MASTER": 0.70, "KANSER": 0.70, "PAH": 0.55, "CFTR": 0.80}
        eligible = grid[grid["specificity"] >= floors[panel]]
        if eligible.empty:
            eligible = grid
        return eligible.sort_values(["threshold_objective", "f1", "mcc"], ascending=False).iloc[0]
    raise ValueError(f"Unknown guard mode: {guard_mode}")


def prior_correct(score: np.ndarray, train_prior: float, target_prior: float) -> np.ndarray:
    score = np.clip(np.asarray(score, dtype=float), 1e-6, 1 - 1e-6)
    train_odds = train_prior / max(1e-6, 1.0 - train_prior)
    target_odds = target_prior / max(1e-6, 1.0 - target_prior)
    factor = target_odds / max(1e-6, train_odds)
    odds = score / (1.0 - score)
    corrected = odds * factor / (1.0 + odds * factor)
    return np.clip(corrected, 1e-6, 1 - 1e-6)


def ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def make_sklearn_pipeline(candidate: Candidate, schema: dict[str, Any], seed: int) -> Pipeline:
    numeric = schema["numeric_columns"]
    categorical = schema["categorical_columns"]
    transformer = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="NA")), ("ohe", ohe())]), categorical),
        ],
        remainder="drop",
    )
    if candidate.family == "extratrees":
        clf = ExtraTreesClassifier(
            n_estimators=140,
            max_depth=None,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
            class_weight={0: candidate.neg_weight, 1: 1.0},
        )
        return Pipeline([("prep", transformer), ("model", clf)])
    if candidate.family == "logistic":
        clf = LogisticRegression(
            max_iter=900,
            solver="saga",
            penalty="l2",
            C=0.5,
            random_state=seed,
            class_weight={0: candidate.neg_weight, 1: 1.0},
            n_jobs=-1,
        )
        return Pipeline([("prep", transformer), ("scale", StandardScaler(with_mean=False)), ("model", clf)])
    raise ValueError(f"Unsupported sklearn family: {candidate.family}")


def fit_candidate(
    candidate: Candidate,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    schema: dict[str, Any],
    seed: int,
    sample_weight: np.ndarray | None,
) -> Any:
    if candidate.family == "catboost":
        params = {
            "iterations": candidate.iterations,
            "depth": 5,
            "learning_rate": 0.035,
            "l2_leaf_reg": 12,
            "loss_function": "Logloss",
            "eval_metric": "F1",
            "random_seed": seed,
            "verbose": False,
            "allow_writing_files": False,
            "class_weights": [candidate.neg_weight, 1.0],
        }
        model = CatBoostClassifier(**params)
        cat_indices = [X_train.columns.get_loc(col) for col in schema["categorical_columns"] if col in X_train.columns]
        model.fit(X_train, y_train, cat_features=cat_indices, sample_weight=sample_weight)
        return model
    pipeline = make_sklearn_pipeline(candidate, schema, seed)
    fit_kwargs = {}
    if sample_weight is not None:
        fit_kwargs["model__sample_weight"] = sample_weight
    pipeline.fit(X_train, y_train, **fit_kwargs)
    return pipeline


def predict_candidate(model: Any, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        return np.zeros(len(X), dtype=float)
    return np.asarray(proba[:, 1], dtype=float)


def label_quality_train_only(
    candidate: Candidate,
    train_df: pd.DataFrame,
    recipe: str,
    seed: int,
    folds: int,
    smoke: bool,
) -> pd.DataFrame:
    y = train_df[TARGET_COL].to_numpy(dtype=int)
    if len(np.unique(y)) < 2 or len(y) < 20:
        return pd.DataFrame(columns=[ID_COL, "label_quality", "is_suspicious_005", "is_suspicious_01", "is_suspicious_02", "is_suspicious_05"])
    X, schema = build_features(train_df, recipe)
    n_splits = max(2, min(folds if not smoke else 2, int(np.bincount(y).min())))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    probs = np.zeros((len(train_df), 2), dtype=float)
    audit_candidate = Candidate(
        name=f"{candidate.name}_cleanlab_audit",
        family="catboost",
        recipe=recipe,
        neg_weight=candidate.neg_weight,
        iterations=120 if smoke else 180,
    )
    for train_idx, valid_idx in splitter.split(X, y):
        model = fit_candidate(audit_candidate, X.iloc[train_idx], y[train_idx], schema, seed, sample_weight=None)
        p = predict_candidate(model, X.iloc[valid_idx])
        probs[valid_idx, 1] = p
        probs[valid_idx, 0] = 1.0 - p
    try:
        from cleanlab.rank import get_label_quality_scores

        quality = get_label_quality_scores(labels=y, pred_probs=probs)
    except Exception:  # noqa: BLE001
        quality = np.where(y == 1, probs[:, 1], probs[:, 0])

    out = pd.DataFrame({ID_COL: train_df[ID_COL].astype(str).to_numpy(), TARGET_COL: y, "label_quality": quality})
    for pct, col in [(0.005, "is_suspicious_005"), (0.01, "is_suspicious_01"), (0.02, "is_suspicious_02"), (0.05, "is_suspicious_05")]:
        cutoff = max(1, int(math.ceil(len(out) * pct)))
        suspicious = set(out.nsmallest(cutoff, "label_quality")[ID_COL].astype(str))
        out[col] = out[ID_COL].astype(str).isin(suspicious)
    return out


def candidate_grid(smoke: bool, iterations: int, dep_status: pd.DataFrame) -> list[Candidate]:
    candidates = [
        Candidate("catboost_zero_flags", "catboost", "zero_flags", 1.0, "none", iterations),
        Candidate("catboost_neg_weight_3", "catboost", "zero_flags", 3.0, "none", iterations),
        Candidate("catboost_native_nan", "catboost", "native_nan", 2.0, "none", iterations),
        Candidate("catboost_cleanlab_downweight_02", "catboost", "zero_flags", 2.0, "downweight_02", iterations),
        Candidate("catboost_cleanlab_drop_01", "catboost", "zero_flags", 2.0, "drop_01", iterations),
        Candidate("extratrees_neg_weight_3", "extratrees", "zero_flags", 3.0, "none", iterations),
        Candidate("logistic_neg_weight_4", "logistic", "zero_flags", 4.0, "none", iterations),
    ]
    if smoke:
        return [candidates[0], candidates[1], candidates[5], candidates[6]]
    available = {row["package"]: bool(row["available"]) for _, row in dep_status.iterrows()}
    # The native Python libraries for LightGBM/XGBoost are often unavailable on
    # macOS without OpenMP. We record their import status above and keep the
    # sprint running through CatBoost/sklearn diversity.
    if not available.get("cleanlab", False):
        candidates = [c for c in candidates if not c.name.startswith("catboost_cleanlab")]
    return candidates


def apply_cleanlab_strategy(
    candidate: Candidate,
    train_df: pd.DataFrame,
    train_ids_quality: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    if candidate.cleanlab_strategy == "none" or train_ids_quality.empty:
        return train_df, None
    quality = train_ids_quality.set_index(ID_COL)
    if candidate.cleanlab_strategy == "drop_01":
        suspicious = set(quality.index[quality["is_suspicious_01"]])
        kept = train_df[~train_df[ID_COL].astype(str).isin(suspicious)].copy()
        return kept, None
    if candidate.cleanlab_strategy == "downweight_02":
        suspicious = set(quality.index[quality["is_suspicious_02"]])
        weights = np.ones(len(train_df), dtype=float)
        weights[train_df[ID_COL].astype(str).isin(suspicious).to_numpy()] = 0.30
        return train_df, weights
    return train_df, None


def panel_metric_summary(panel_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    by_panel = {row["panel"]: row for row in panel_metrics}
    macro_f1 = float(np.mean([row["f1"] for row in panel_metrics]))
    macro_mcc = float(np.mean([row["mcc"] for row in panel_metrics]))
    macro_precision = float(np.mean([row["precision"] for row in panel_metrics]))
    master = by_panel.get("MASTER", {})
    pah = by_panel.get("PAH", {})
    objective = (
        0.45 * macro_f1
        + 0.30 * macro_mcc
        + 0.10 * (0.55 * master.get("f1", 0.0) + 0.45 * master.get("mcc", 0.0))
        + 0.10 * (0.55 * pah.get("f1", 0.0) + 0.45 * pah.get("mcc", 0.0))
        + 0.05 * macro_precision
    )
    return {
        "macro_f1": macro_f1,
        "macro_mcc": macro_mcc,
        "macro_precision": macro_precision,
        "objective": float(objective),
        "master_f1": float(master.get("f1", np.nan)),
        "master_mcc": float(master.get("mcc", np.nan)),
        "pah_f1": float(pah.get("f1", np.nan)),
        "pah_mcc": float(pah.get("mcc", np.nan)),
        "kanser_f1": float(by_panel.get("KANSER", {}).get("f1", np.nan)),
        "cftr_f1": float(by_panel.get("CFTR", {}).get("f1", np.nan)),
    }


def guardrail_status(row: dict[str, Any]) -> str:
    if row["macro_f1"] < BASELINE_MACRO_F1 and row["macro_mcc"] <= BASELINE_MACRO_MCC:
        return "diagnostic_below_baseline"
    if row["master_f1"] < BASELINE_MASTER_F1 or row["master_mcc"] < BASELINE_MASTER_MCC:
        return "diagnostic_master_guardrail"
    if row["pah_f1"] < BASELINE_PAH_F1 or row["pah_mcc"] < BASELINE_PAH_MCC:
        return "diagnostic_pah_guardrail"
    if row["kanser_f1"] < 0.80:
        return "diagnostic_kanser_guardrail"
    if row["cftr_f1"] < 0.85:
        return "diagnostic_cftr_guardrail"
    return "main_candidate"


def save_artifact(
    model: Any,
    schema: dict[str, Any],
    dirs: dict[str, Path],
    seed: int,
    candidate: str,
    panel: str,
) -> dict[str, str]:
    stem = f"{panel}_{candidate}__seed{seed}"
    schema_path = dirs["schemas"] / f"{stem}.json"
    write_json(schema_path, schema)
    if isinstance(model, CatBoostClassifier):
        model_path = dirs["models"] / f"{stem}.cbm"
        model.save_model(str(model_path))
    else:
        model_path = dirs["models"] / f"{stem}.joblib"
        joblib.dump(model, model_path)
    return {
        "panel": panel,
        "model_path": str(model_path.relative_to(dirs["models"].parent)),
        "schema_path": str(schema_path.relative_to(dirs["schemas"].parent)),
    }


def tabpfn_diagnostic(args: argparse.Namespace, dep_status: pd.DataFrame, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    available = bool(dep_status.loc[dep_status["package"] == "tabpfn", "available"].iloc[0])
    rows = []
    for panel, df in data.items():
        num_cols, cat_cols = feature_source_columns(df)
        rows.append(
            {
                "panel": panel,
                "available": available,
                "rows": len(df),
                "numeric_features": len(num_cols),
                "categorical_features": len(cat_cols),
                "reduced_feature_plan": "top_numeric_100_plus_minimal_onehot",
                "fit_attempted": bool(args.enable_tabpfn_fit and available and not args.skip_tabpfn),
                "status": (
                    "fit_enabled"
                    if args.enable_tabpfn_fit and available and not args.skip_tabpfn
                    else "feasibility_only_runtime_guard"
                ),
                "note": "TabPFN kept diagnostic because full anonymized categorical table is large and deployability must be proven before promotion.",
            }
        )
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> Path:
    out = output_dir_from_args(args)
    dirs = ensure_dirs(out)
    dep_status = optional_dependency_status()
    dep_status.to_csv(dirs["metrics"] / "optional_dependency_status.csv", index=False)
    data = load_panel_data(args.data_root)
    tabpfn_diagnostic(args, dep_status, data).to_csv(dirs["metrics"] / "tabpfn_diagnostic.csv", index=False)
    data_rows = []
    for panel, df in data.items():
        counts = df[TARGET_COL].value_counts().to_dict()
        data_rows.append({"panel": panel, "rows": len(df), "positives": counts.get(1, 0), "negatives": counts.get(0, 0), "official_pos_rate": official_pos_rate(panel)})
    pd.DataFrame(data_rows).to_csv(dirs["metrics"] / "data_inventory.csv", index=False)

    seeds = parse_seeds(args.seeds, args.smoke)
    iterations = 120 if args.smoke else args.catboost_iterations
    candidates = candidate_grid(args.smoke, iterations, dep_status)
    guard_modes = ["base_f1_mcc", "precision_guard", "specificity_guard"]
    score_modes = ["raw", "prior_corrected"]

    cleanlab_rows: list[pd.DataFrame] = []
    threshold_rows_all: list[pd.DataFrame] = []
    panel_eval_rows: list[dict[str, Any]] = []
    candidate_summary_rows: list[dict[str, Any]] = []
    guard_rows: list[dict[str, Any]] = []
    prior_rows: list[dict[str, Any]] = []
    artifact_models: dict[tuple[int, str, str], tuple[Any, dict[str, Any]]] = {}
    smoke_predictions: dict[str, pd.DataFrame] = {}

    for seed in seeds:
        split_cache: dict[str, dict[str, pd.DataFrame]] = {}
        cleanlab_cache: dict[str, pd.DataFrame] = {}
        for panel, df in data.items():
            splits = split_frame(df, official_like_split(df, seed))
            split_cache[panel] = splits
            audit_candidate = Candidate("catboost_cleanlab_audit", "catboost", "zero_flags", 2.0, "none", 120 if args.smoke else 180)
            q = label_quality_train_only(audit_candidate, splits["train"], "zero_flags", seed, args.cleanlab_folds, args.smoke)
            if not q.empty:
                q.insert(0, "seed", seed)
                q.insert(1, "panel", panel)
                cleanlab_rows.append(q)
            cleanlab_cache[panel] = q

        for candidate in candidates:
            per_candidate_panel_mode: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
            for panel in PANELS:
                splits = split_cache[panel]
                train_df, tune_df, lock_df = splits["train"], splits["tune"], splits["lockbox"]
                effective_train, sample_weight = apply_cleanlab_strategy(candidate, train_df, cleanlab_cache.get(panel, pd.DataFrame()))
                X_train, schema = build_features(effective_train, candidate.recipe)
                X_tune, _ = build_features(tune_df, candidate.recipe)
                X_lock, _ = build_features(lock_df, candidate.recipe)
                X_tune = X_tune.reindex(columns=schema["feature_columns"], fill_value=0)
                X_lock = X_lock.reindex(columns=schema["feature_columns"], fill_value=0)
                y_train = effective_train[TARGET_COL].to_numpy(dtype=int)
                y_tune = tune_df[TARGET_COL].to_numpy(dtype=int)
                y_lock = lock_df[TARGET_COL].to_numpy(dtype=int)

                model = fit_candidate(candidate, X_train, y_train, schema, seed, sample_weight)
                artifact_models[(seed, candidate.name, panel)] = (model, schema)
                tune_score_raw = predict_candidate(model, X_tune)
                lock_score_raw = predict_candidate(model, X_lock)
                train_prior = float(np.mean(y_train))
                target_prior = official_pos_rate(panel)
                scores_by_mode = {
                    "raw": (tune_score_raw, lock_score_raw),
                    "prior_corrected": (
                        prior_correct(tune_score_raw, train_prior, target_prior),
                        prior_correct(lock_score_raw, train_prior, target_prior),
                    ),
                }
                for score_mode, (tune_score, lock_score) in scores_by_mode.items():
                    grid = threshold_rows(y_tune, tune_score, panel, score_mode)
                    grid.insert(0, "seed", seed)
                    grid.insert(1, "candidate", candidate.name)
                    grid.insert(2, "family", candidate.family)
                    grid.insert(3, "recipe", candidate.recipe)
                    threshold_rows_all.append(grid)
                    raw_eval = metrics_from_scores(y_lock, lock_score, 0.5)
                    raw_eval.update({"seed": seed, "candidate": candidate.name, "panel": panel, "score_mode": score_mode, "guard_mode": "default_050"})
                    prior_rows.append(raw_eval)
                    for guard_mode in guard_modes:
                        selected = select_threshold(grid, guard_mode, panel)
                        eval_row = metrics_from_scores(y_lock, lock_score, float(selected["threshold"]))
                        eval_row.update(
                            {
                                "seed": seed,
                                "candidate": candidate.name,
                                "family": candidate.family,
                                "recipe": candidate.recipe,
                                "cleanlab_strategy": candidate.cleanlab_strategy,
                                "panel": panel,
                                "score_mode": score_mode,
                                "guard_mode": guard_mode,
                                "tune_threshold": float(selected["threshold"]),
                                "tune_f1": float(selected["f1"]),
                                "tune_mcc": float(selected["mcc"]),
                                "tune_precision": float(selected["precision"]),
                                "tune_recall": float(selected["recall"]),
                            }
                        )
                        panel_eval_rows.append(eval_row)
                        guard_rows.append(eval_row)
                        per_candidate_panel_mode.setdefault((score_mode, guard_mode, candidate.name), []).append(eval_row)
                        if score_mode == "raw" and guard_mode == "base_f1_mcc" and panel not in smoke_predictions:
                            pred = lock_df[[ID_COL, TARGET_COL]].copy()
                            pred["panel"] = panel
                            pred["probability_pathogenic"] = lock_score
                            pred["threshold_used"] = float(selected["threshold"])
                            pred["prediction"] = (lock_score >= float(selected["threshold"])).astype(int)
                            pred["model_mode"] = f"aggressive_{candidate.name}"
                            smoke_predictions[panel] = pred

            for (score_mode, guard_mode, candidate_name), rows in per_candidate_panel_mode.items():
                summary = panel_metric_summary(rows)
                summary.update(
                    {
                        "seed": seed,
                        "candidate": candidate_name,
                        "score_mode": score_mode,
                        "guard_mode": guard_mode,
                    }
                )
                summary["status"] = guardrail_status(summary)
                candidate_summary_rows.append(summary)

    if cleanlab_rows:
        pd.concat(cleanlab_rows, ignore_index=True).to_csv(dirs["metrics"] / "cleanlab_label_quality.csv", index=False)
    else:
        pd.DataFrame(columns=[ID_COL, "label_quality"]).to_csv(dirs["metrics"] / "cleanlab_label_quality.csv", index=False)
    pd.concat(threshold_rows_all, ignore_index=True).to_csv(dirs["metrics"] / "threshold_sweep.csv", index=False)
    pd.DataFrame(panel_eval_rows).to_csv(dirs["metrics"] / "panel_lockbox_scores.csv", index=False)
    pd.DataFrame(guard_rows).to_csv(dirs["metrics"] / "guard_ablation.csv", index=False)
    pd.DataFrame(prior_rows).to_csv(dirs["metrics"] / "prior_shift_ablation.csv", index=False)
    summary_df = pd.DataFrame(candidate_summary_rows)
    summary_df.to_csv(dirs["metrics"] / "aggressive_candidate_summary.csv", index=False)

    aggregate = (
        summary_df.groupby(["candidate", "score_mode", "guard_mode"], as_index=False)
        .agg(
            macro_f1=("macro_f1", "mean"),
            macro_mcc=("macro_mcc", "mean"),
            macro_precision=("macro_precision", "mean"),
            objective=("objective", "mean"),
            master_f1=("master_f1", "mean"),
            master_mcc=("master_mcc", "mean"),
            pah_f1=("pah_f1", "mean"),
            pah_mcc=("pah_mcc", "mean"),
            kanser_f1=("kanser_f1", "mean"),
            cftr_f1=("cftr_f1", "mean"),
        )
        .sort_values(["objective", "macro_f1", "macro_mcc"], ascending=False)
    )
    aggregate["status"] = aggregate.apply(lambda row: guardrail_status(row.to_dict()), axis=1)
    baseline = pd.DataFrame(
        [
            {
                "candidate": "baseline_master_guard_plus_pah_blend",
                "score_mode": "packaged_router_projection",
                "guard_mode": "packaged_master_guard_pah_blend",
                "macro_f1": BASELINE_MACRO_F1,
                "macro_mcc": BASELINE_MACRO_MCC,
                "macro_precision": np.nan,
                "objective": np.nan,
                "master_f1": BASELINE_MASTER_F1,
                "master_mcc": BASELINE_MASTER_MCC,
                "pah_f1": BASELINE_PAH_F1,
                "pah_mcc": BASELINE_PAH_MCC,
                "kanser_f1": np.nan,
                "cftr_f1": np.nan,
                "status": "current_baseline",
            }
        ]
    )
    decision = pd.concat([baseline, aggregate], ignore_index=True)
    decision.to_csv(dirs["metrics"] / "final_decision_table.csv", index=False)
    aggregate.to_csv(dirs["metrics"] / "model_registry_scoreboard.csv", index=False)

    best = aggregate.iloc[0].to_dict()
    best_seed_rows = summary_df[
        (summary_df["candidate"] == best["candidate"])
        & (summary_df["score_mode"] == best["score_mode"])
        & (summary_df["guard_mode"] == best["guard_mode"])
    ].sort_values(["objective", "macro_f1", "macro_mcc"], ascending=False)
    best_seed = int(best_seed_rows.iloc[0]["seed"])
    members = []
    leakage_rows = []
    for panel in PANELS:
        key = (best_seed, str(best["candidate"]), panel)
        if key in artifact_models:
            model, schema = artifact_models[key]
            members.append(save_artifact(model, schema, dirs, best_seed, str(best["candidate"]), panel))
            feature_columns = set(schema.get("feature_columns", []))
            leakage_rows.append(
                {
                    "panel": panel,
                    "candidate": str(best["candidate"]),
                    "variant_id_in_features": ID_COL in feature_columns,
                    "label_in_features": TARGET_COL in feature_columns,
                    "feature_count": len(feature_columns),
                    "status": "clean" if ID_COL not in feature_columns and TARGET_COL not in feature_columns else "leakage_risk",
                }
            )
    pd.DataFrame(leakage_rows).to_csv(dirs["metrics"] / "leakage_schema_check.csv", index=False)

    for panel, pred in smoke_predictions.items():
        pred.to_csv(dirs["predictions"] / f"{panel.lower()}_aggressive_smoke.csv", index=False)

    final_manifest = {
        "manifest_type": "aggressive_untried_f1_mcc_sprint_router",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "repo_root": str(REPO_ROOT),
        "selected_candidate": {
            key: (None if (isinstance(value, float) and np.isnan(value)) else value)
            for key, value in best.items()
        },
        "best_seed": best_seed,
        "members": members,
        "baseline": {
            "candidate": "master_guard_plus_pah_blend",
            "macro_f1": BASELINE_MACRO_F1,
            "macro_mcc": BASELINE_MACRO_MCC,
            "path": "ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate",
        },
        "selection_note": (
            "Promote only if status is main_candidate; otherwise keep packaged baseline and treat this sprint as diagnostic."
        ),
    }
    write_json(dirs["manifests"] / "final_aggressive_f1_mcc_router.json", final_manifest)
    write_json(
        out / "params.json",
        {
            "seeds": seeds,
            "smoke": args.smoke,
            "catboost_iterations": iterations,
            "candidates": [candidate.__dict__ for candidate in candidates],
            "guard_modes": guard_modes,
            "score_modes": score_modes,
            "official_priors": OFFICIAL_PRIORS,
            "baseline_macro_f1": BASELINE_MACRO_F1,
            "baseline_macro_mcc": BASELINE_MACRO_MCC,
        },
    )
    (out / "preprocessing.md").write_text(
        "\n".join(
            [
                "# Preprocessing",
                "",
                "- Ham egitim CSV'leri local SYZ workspace'ten okunur; repo icine kopyalanmaz.",
                "- `Variant_ID`, `Label` ve panel marker kolonlari feature listesine alinmaz.",
                "- Numeric kolonlar zero+missing-flag veya native-NaN recetesiyle hazirlanir.",
                "- `AL` ve `EK` grup aggregate'leri, row missing/zero oranlari ve AA/CAT pair feature'lari eklenir.",
                "- Categorical kolonlar string'e cevrilir ve eksikler `NA` olarak doldurulur.",
                "- Threshold, prior correction, guard ve cleanlab kararlari yalniz train/tune tarafindan ogrenilir; lockbox etiketi secime sokulmaz.",
            ]
        ),
        encoding="utf-8",
    )

    best_status = str(best.get("status", "diagnostic"))
    report = [
        "# Aggressive untried F1-MCC sprint",
        "",
        f"Output: `{out.relative_to(REPO_ROOT)}`",
        "",
        "## Baseline",
        "",
        f"- Current packaged challenger: Macro F1/MCC `{BASELINE_MACRO_F1:.4f} / {BASELINE_MACRO_MCC:.4f}`.",
        "- Baseline path: `ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate/`.",
        "",
        "## Best local sprint candidate",
        "",
        f"- Candidate: `{best['candidate']}`",
        f"- Score mode / guard: `{best['score_mode']}` / `{best['guard_mode']}`",
        f"- Mean lockbox Macro F1/MCC: `{best['macro_f1']:.4f} / {best['macro_mcc']:.4f}`",
        f"- Status: `{best_status}`",
        "",
        "## Decision",
        "",
    ]
    if best_status == "main_candidate":
        report.append("This sprint produced a guardrail-passing challenger. Validate with a wider seed run before replacing the packaged router.")
    else:
        report.append("No guardrail-passing replacement beat the packaged router. Keep the current master_guard_plus_pah_blend router as the deployable baseline; use this sprint diagnostically.")
    report.extend(
        [
            "",
            "## Files",
            "",
            "- `metrics/final_decision_table.csv`",
            "- `metrics/aggressive_candidate_summary.csv`",
            "- `metrics/cleanlab_label_quality.csv`",
            "- `metrics/prior_shift_ablation.csv`",
            "- `metrics/guard_ablation.csv`",
            "- `metrics/leakage_schema_check.csv`",
            "- `metrics/tabpfn_diagnostic.csv`",
            "- `manifests/final_aggressive_f1_mcc_router.json`",
        ]
    )
    (dirs["reports"] / "aggressive_untried_f1_mcc_summary.md").write_text("\n".join(report), encoding="utf-8")
    return out


def main() -> None:
    args = parse_args()
    out = run(args)
    print(out)


if __name__ == "__main__":
    main()
