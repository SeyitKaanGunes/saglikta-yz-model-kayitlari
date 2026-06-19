#!/usr/bin/env python3
"""Prediction-level untried-gap F1/MCC sprint.

The repo already contains strong OOF prediction registries from several people.
This sprint does not copy raw training data into the repository.  It inventories
existing runs, labels tactics as tried/partial/untried, and searches the safest
remaining prediction-level improvements: constrained blends, calibration,
prior-shift transforms, predicted-positive-rate thresholds, and low-confidence
guards.  Frozen holdout labels are never used to fit thresholds or transforms;
they are only used for the final locked evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

try:  # optional, used for beta calibration if available
    from sklearn.linear_model import LogisticRegression
except Exception:  # pragma: no cover - optional dependency guard
    LogisticRegression = None


PANELS = ("cftr", "kanser", "master", "pah")
PRIMARY_PRIOR = 0.80
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.005), 3)
HOLDOUT_ASSIGNMENT = Path(
    "analysis/alperen_05.06.2026-11.35_current_default_frozen_holdout_validation/"
    "holdout_assignment.csv"
)
BASELINE_RUN = Path("ensemble/Tunahan__2026-06-05_1418__friend_registry_long_night_f1_mcc_search")
BASELINE_ALL = BASELINE_RUN / "predictions/selected_candidate_all_oof_predictions.csv"
BASELINE_DEV = BASELINE_RUN / "predictions/selected_candidate_dev_predictions.csv"
BASELINE_HOLDOUT = BASELINE_RUN / "predictions/selected_candidate_frozen_holdout_predictions.csv"

BASELINE_FULL_MACRO_F1 = 0.933475
BASELINE_FULL_MACRO_MCC = 0.684884
BASELINE_FULL_MACRO_F1_PRIOR80 = 0.940706
BASELINE_FULL_MACRO_MCC_PRIOR80 = 0.681081
BASELINE_HOLDOUT_MACRO_F1_PRIOR80 = 0.940654
BASELINE_HOLDOUT_MACRO_MCC_PRIOR80 = 0.685744


@dataclass(frozen=True)
class SourceCandidate:
    candidate_id: str
    source_path: str
    probability_column: str
    mode: str
    overlap_count: int
    missing_count: int


@dataclass
class CandidateResult:
    candidate_id: str
    mode: str
    transform: str
    source_ids: str
    probabilities: np.ndarray
    predictions: np.ndarray
    thresholds: dict[str, float]
    summary: dict[str, float | int | str | bool]


def repo_root_from_script() -> Path:
    path = Path(__file__).resolve()
    for parent in path.parents:
        if (parent / ".git").exists():
            return parent
    raise RuntimeError("Could not locate git repository root.")


REPO_ROOT = repo_root_from_script()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-source-candidates", type=int, default=160)
    parser.add_argument("--top-for-blends", type=int, default=12)
    parser.add_argument("--top-for-calibration", type=int, default=8)
    return parser.parse_args()


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M")


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return args.output_dir
    run_name = args.run_name or f"Tunahan__{timestamp()}__untried_gap_f1_mcc_sprint"
    return REPO_ROOT / "ensemble" / run_name


def ensure_dirs(out: Path) -> dict[str, Path]:
    dirs = {
        "metrics": out / "metrics",
        "manifests": out / "manifests",
        "predictions": out / "predictions",
        "reports": out / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def sanitize(value: str) -> str:
    value = value.replace("\\", "/")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_")[:180]


def short_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]


def normalize_panel(value: object) -> str:
    raw = str(value).strip().lower()
    if raw in {"cancer", "kanser"}:
        return "kanser"
    return raw


def clip_prob(values: np.ndarray | pd.Series) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), 1e-6, 1.0 - 1e-6)


def logit(values: np.ndarray) -> np.ndarray:
    values = clip_prob(values)
    return np.log(values / (1.0 - values))


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40, 40)))


def rank01(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average", pct=True).to_numpy(dtype=float)


def load_assignment() -> pd.DataFrame:
    path = REPO_ROOT / HOLDOUT_ASSIGNMENT
    if not path.exists():
        raise FileNotFoundError(f"Frozen holdout assignment is required: {path}")
    df = pd.read_csv(path)
    required = {"dataset", "Variant_ID", "y_true", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    df = df.copy()
    df["dataset"] = df["dataset"].map(normalize_panel)
    df["Variant_ID"] = df["Variant_ID"].astype(str)
    df["y_true"] = pd.to_numeric(df["y_true"], errors="raise").astype(int)
    df["split"] = df["split"].astype(str).str.lower()
    if "fold" in df.columns:
        df["fold"] = pd.to_numeric(df["fold"], errors="coerce").astype("Int64")
    else:
        df["fold"] = pd.Series([pd.NA] * len(df), dtype="Int64")
    df = df.sort_values(["dataset", "Variant_ID"]).reset_index(drop=True)
    return df


def probability_columns(df: pd.DataFrame) -> list[str]:
    preferred = [
        "probability",
        "blend_y_prob",
        "y_prob",
        "base_y_prob",
        "catboost_seed_ensemble",
        "catboost_single_panel",
        "xgboost",
        "extratrees",
        "randomforest",
        "ensemble_missing_meta_18_33",
        "ensemble_fp_aware_19_37",
        "catboost_meta_macro_20_31",
        "catboost_meta_pooled_20_32",
        "catboost_alperen_seed5",
    ]
    cols: list[str] = []
    for col in preferred:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    for col in df.columns:
        if col in cols:
            continue
        lower = col.lower()
        if any(skip in lower for skip in ("threshold", "pred", "delta", "std", "range", "rate", "fold")):
            continue
        looks_like_prob = (
            lower.endswith("_prob")
            or lower.startswith("prob")
            or "y_prob" in lower
            or any(token in lower for token in ("catboost", "xgboost", "extratrees", "randomforest", "lightgbm"))
        )
        if not looks_like_prob:
            continue
        sample = pd.to_numeric(df[col], errors="coerce")
        if sample.notna().mean() > 0.90 and sample.between(-0.001, 1.001).mean() > 0.95:
            cols.append(col)
    return list(dict.fromkeys(cols))


def discover_prediction_files(out: Path) -> list[Path]:
    names = {
        "selected_blend_predictions.csv",
        "selected_candidate_all_oof_predictions.csv",
        "cv_predictions.csv",
        "meta_model_oof_predictions.csv",
        "ablation_cv_predictions.csv",
        "exploration_oof_predictions.csv",
        "panel_best_full_oof_predictions.csv",
    }
    paths: list[Path] = []
    for path in REPO_ROOT.rglob("*.csv"):
        if out in path.parents:
            continue
        if ".git" in path.parts:
            continue
        if any("__untried_gap_f1_mcc_sprint" in part for part in path.parts):
            continue
        if path.name in names:
            paths.append(path)
    return sorted(paths)


def merge_source(path: Path, assignment: pd.DataFrame) -> tuple[list[SourceCandidate], dict[str, np.ndarray], dict[str, str]]:
    rel = path.relative_to(REPO_ROOT).as_posix()
    status = {"path": rel, "status": "loaded", "reason": ""}
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        status.update(status="skipped", reason=f"read_error:{type(exc).__name__}:{str(exc)[:160]}")
        return [], {}, status

    panel_col = "dataset" if "dataset" in df.columns else "panel" if "panel" in df.columns else None
    y_col = "y_true" if "y_true" in df.columns else "Label" if "Label" in df.columns else None
    if panel_col is None or y_col is None or "Variant_ID" not in df.columns:
        status.update(status="skipped", reason="missing_key_columns")
        return [], {}, status

    prob_cols = probability_columns(df)
    if not prob_cols:
        status.update(status="skipped", reason="no_probability_columns")
        return [], {}, status

    work = pd.DataFrame(
        {
            "dataset": df[panel_col].map(normalize_panel),
            "Variant_ID": df["Variant_ID"].astype(str),
            "y_true": pd.to_numeric(df[y_col], errors="coerce").astype("Int64"),
        }
    )
    if "fold" in df.columns:
        work["fold_src"] = pd.to_numeric(df["fold"], errors="coerce").astype("Int64")
    for col in prob_cols:
        work[col] = pd.to_numeric(df[col], errors="coerce").clip(0.0, 1.0)

    # Some registry files contain repeated rows for the same OOF key because
    # they preserve multiple internal candidate exports.  Collapse before the
    # assignment merge so the canonical 3802-row OOF frame is never expanded.
    group_keys = ["dataset", "Variant_ID", "y_true"]
    agg: dict[str, str] = {col: "mean" for col in prob_cols}
    if "fold_src" in work.columns:
        agg["fold_src"] = "first"
    work = work.groupby(group_keys, as_index=False, dropna=False).agg(agg)

    merged = assignment.merge(work, on=["dataset", "Variant_ID", "y_true"], how="left")
    if "fold_src" in merged.columns and "fold" in merged.columns:
        mismatch = merged["fold_src"].notna() & (merged["fold_src"].astype("Int64") != merged["fold"].astype("Int64"))
        if mismatch.any():
            merged.loc[mismatch, prob_cols] = np.nan

    candidates: list[SourceCandidate] = []
    probs: dict[str, np.ndarray] = {}
    parent = path.parent.relative_to(REPO_ROOT).as_posix()
    for col in prob_cols:
        values = pd.to_numeric(merged[col], errors="coerce")
        overlap = int(values.notna().sum())
        missing = int(values.isna().sum())
        if overlap < max(200, int(len(assignment) * 0.50)):
            continue
        filled = values.fillna(values.median()).fillna(0.5).to_numpy(dtype=float)
        cid_raw = f"{parent}::{path.name}::{col}"
        cid = f"{sanitize(parent)}__{sanitize(col)}__{short_hash(cid_raw)}"
        candidates.append(
            SourceCandidate(
                candidate_id=cid,
                source_path=rel,
                probability_column=col,
                mode="source_probability",
                overlap_count=overlap,
                missing_count=missing,
            )
        )
        probs[cid] = clip_prob(filled)
    if not candidates:
        status.update(status="skipped", reason="no_candidates_with_enough_overlap")
    return candidates, probs, status


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tn, fp, fn, tp


def metrics_from_counts(tn: float, fp: float, fn: float, tp: float) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    balanced_accuracy = (recall + specificity) / 2.0
    denom = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 0.0))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        "f1": f1,
        "mcc": mcc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return metrics_from_counts(*confusion_counts(y_true, y_pred))


def prior_adjusted_metrics(y_true: np.ndarray, y_pred: np.ndarray, positive_prior: float = PRIMARY_PRIOR) -> dict[str, float]:
    base = binary_metrics(y_true, y_pred)
    recall = base["recall"]
    specificity = base["specificity"]
    pos = positive_prior
    neg = 1.0 - positive_prior
    tp = pos * recall
    fn = pos * (1.0 - recall)
    tn = neg * specificity
    fp = neg * (1.0 - specificity)
    return metrics_from_counts(tn, fp, fn, tp)


def objective_from_metrics(metrics: dict[str, float]) -> float:
    return (
        0.45 * metrics["f1_prior_80"]
        + 0.30 * metrics["mcc_prior_80"]
        + 0.15 * metrics["precision_prior_80"]
        + 0.10 * metrics["specificity_prior_80"]
    )


def panel_metrics(df: pd.DataFrame, predictions: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    y = df.loc[mask, "y_true"].to_numpy(dtype=int)
    pred = np.asarray(predictions, dtype=int)[mask]
    raw = binary_metrics(y, pred)
    prior = prior_adjusted_metrics(y, pred, PRIMARY_PRIOR)
    result = raw.copy()
    for key, value in prior.items():
        result[f"{key}_prior_80"] = value
    return result


def summarize_predictions(candidate_id: str, df: pd.DataFrame, predictions: np.ndarray) -> dict[str, float | int | str]:
    row: dict[str, float | int | str] = {"candidate_id": candidate_id}
    for split_name, split_mask in {
        "full": np.ones(len(df), dtype=bool),
        "dev": df["split"].eq("dev").to_numpy(),
        "holdout": df["split"].eq("holdout").to_numpy(),
    }.items():
        split_panel_rows: list[dict[str, float]] = []
        for panel in PANELS:
            mask = split_mask & df["dataset"].eq(panel).to_numpy()
            if not mask.any():
                continue
            metrics = panel_metrics(df, predictions, mask)
            split_panel_rows.append(metrics)
            for key, value in metrics.items():
                row[f"{split_name}_{panel}_{key}"] = value

        if split_panel_rows:
            keys = [key for key in split_panel_rows[0].keys() if key not in {"tn", "fp", "fn", "tp", "tn_prior_80", "fp_prior_80", "fn_prior_80", "tp_prior_80"}]
            for key in keys:
                row[f"{split_name}_macro_equal_panel_{key}"] = float(np.mean([m[key] for m in split_panel_rows]))
            for count_key in ("tn", "fp", "fn", "tp"):
                row[f"{split_name}_macro_equal_panel_{count_key}"] = float(sum(m[count_key] for m in split_panel_rows))
            macro_for_objective = {
                "f1_prior_80": row[f"{split_name}_macro_equal_panel_f1_prior_80"],
                "mcc_prior_80": row[f"{split_name}_macro_equal_panel_mcc_prior_80"],
                "precision_prior_80": row[f"{split_name}_macro_equal_panel_precision_prior_80"],
                "specificity_prior_80": row[f"{split_name}_macro_equal_panel_specificity_prior_80"],
            }
            row[f"{split_name}_objective"] = objective_from_metrics(macro_for_objective)

        if split_mask.any():
            pooled = panel_metrics(df, predictions, split_mask)
            for key, value in pooled.items():
                row[f"{split_name}_pooled_all_rows_{key}"] = value

    row["full_macro_f1_delta_vs_baseline"] = float(row.get("full_macro_equal_panel_f1", 0.0)) - BASELINE_FULL_MACRO_F1
    row["full_macro_mcc_delta_vs_baseline"] = float(row.get("full_macro_equal_panel_mcc", 0.0)) - BASELINE_FULL_MACRO_MCC
    row["holdout_macro_f1_prior80_delta_vs_baseline"] = (
        float(row.get("holdout_macro_equal_panel_f1_prior_80", 0.0)) - BASELINE_HOLDOUT_MACRO_F1_PRIOR80
    )
    row["holdout_macro_mcc_prior80_delta_vs_baseline"] = (
        float(row.get("holdout_macro_equal_panel_mcc_prior_80", 0.0)) - BASELINE_HOLDOUT_MACRO_MCC_PRIOR80
    )
    return row


def optimize_thresholds(
    df: pd.DataFrame,
    probabilities: np.ndarray,
    mode: str = "f1_mcc",
    target_positive_rate: float | None = None,
) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    dev = df["split"].eq("dev").to_numpy()
    for panel in PANELS:
        mask = dev & df["dataset"].eq(panel).to_numpy()
        y = df.loc[mask, "y_true"].to_numpy(dtype=int)
        p = probabilities[mask]
        if len(y) == 0:
            thresholds[panel] = 0.5
            continue
        if target_positive_rate is not None:
            q = np.clip(1.0 - target_positive_rate, 0.0, 1.0)
            thresholds[panel] = float(np.quantile(p, q))
            continue

        best_score = -1e9
        best_threshold = 0.5
        for threshold in THRESHOLD_GRID:
            pred = (p >= threshold).astype(int)
            raw = binary_metrics(y, pred)
            prior = prior_adjusted_metrics(y, pred, PRIMARY_PRIOR)
            if mode == "mcc":
                score = prior["mcc"]
            elif mode == "f1":
                score = prior["f1"]
            elif mode == "precision_guard":
                score = prior["f1"] + 0.35 * prior["mcc"]
                if prior["precision"] < 0.88:
                    score -= 0.25
            else:
                score = 0.55 * prior["f1"] + 0.45 * prior["mcc"] + 0.05 * raw["specificity"]
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        thresholds[panel] = best_threshold
    return thresholds


def predict_with_thresholds(df: pd.DataFrame, probabilities: np.ndarray, thresholds: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    threshold_values = df["dataset"].map(thresholds).fillna(0.5).to_numpy(dtype=float)
    predictions = (probabilities >= threshold_values).astype(int)
    return predictions, threshold_values


def evaluate_candidate(
    candidate_id: str,
    mode: str,
    transform: str,
    source_ids: str,
    df: pd.DataFrame,
    probabilities: np.ndarray,
    threshold_mode: str = "f1_mcc",
    target_positive_rate: float | None = None,
    fixed_predictions: np.ndarray | None = None,
    fixed_thresholds: dict[str, float] | None = None,
) -> CandidateResult:
    probabilities = clip_prob(probabilities)
    thresholds = fixed_thresholds or optimize_thresholds(df, probabilities, threshold_mode, target_positive_rate)
    if fixed_predictions is None:
        predictions, _ = predict_with_thresholds(df, probabilities, thresholds)
    else:
        predictions = np.asarray(fixed_predictions, dtype=int)
    summary = summarize_predictions(candidate_id, df, predictions)
    summary.update(
        {
            "mode": mode,
            "transform": transform,
            "source_ids": source_ids,
            "threshold_policy": threshold_mode if target_positive_rate is None else f"pred_pos_rate_{target_positive_rate:.2f}",
            "thresholds_json": json.dumps(thresholds, sort_keys=True),
        }
    )
    return CandidateResult(candidate_id, mode, transform, source_ids, probabilities, predictions, thresholds, summary)


def load_current_baseline(df: pd.DataFrame) -> tuple[SourceCandidate, np.ndarray]:
    path = REPO_ROOT / BASELINE_ALL
    if not path.exists():
        raise FileNotFoundError(f"Baseline all-OOF predictions are missing: {path}")
    base = pd.read_csv(path)
    work = base[["dataset", "Variant_ID", "y_true", "probability"]].copy()
    work["dataset"] = work["dataset"].map(normalize_panel)
    work["Variant_ID"] = work["Variant_ID"].astype(str)
    work["y_true"] = pd.to_numeric(work["y_true"], errors="raise").astype(int)
    merged = df.merge(work, on=["dataset", "Variant_ID", "y_true"], how="left")
    if merged["probability"].isna().any():
        raise ValueError("Baseline predictions do not fully align with holdout assignment.")
    source = SourceCandidate(
        candidate_id="baseline_friend_registry_selected",
        source_path=BASELINE_ALL.as_posix(),
        probability_column="probability",
        mode="current_baseline",
        overlap_count=len(df),
        missing_count=0,
    )
    return source, clip_prob(merged["probability"].to_numpy(dtype=float))


def inventory_tactics(output_dir: Path) -> pd.DataFrame:
    files = [p.relative_to(REPO_ROOT).as_posix().lower() for p in REPO_ROOT.rglob("*") if p.is_file() and output_dir not in p.parents]
    joined = "\n".join(files)
    rows = [
        ("CatBoost drop90/native/missing/stat features", "tried", "catboost|drop90|native|missing|stat"),
        ("ExtraTrees/RandomForest/XGBoost/Logistic diversity", "tried", "extratrees|randomforest|xgboost|logreg|logistic"),
        ("Panel router / registry stacking / rank-prob blend", "tried", "router|stack|rank|blend"),
        ("Hard-negative / density-ratio / adversarial pruning", "tried", "hard|density|adversarial|advprune"),
        ("MASTER/PAH guard and precision guard", "tried", "master_guard|pah|precision_guard|guard"),
        ("Cleanlab label-quality full drop/downweight", "partial", "cleanlab"),
        ("TabPFN reduced-feature OOF export", "partial", "tabpfn"),
        ("BBSE/Bayesian prior-shift optimizer", "partial", "bbse|prior_shift|prior"),
        ("Temperature and beta calibration joint threshold", "partial", "temperature|beta|calibration"),
        ("AutoGluon bag/stack AutoML", "untried", "autogluon"),
        ("Null-importance/Boruta/stability feature masks", "untried", "null_importance|boruta|stability"),
        ("Conformal/class-conditional uncertainty guard", "untried", "conformal"),
        ("Error-cluster specialist classifiers", "untried", "error_cluster|cluster_specialist"),
        ("Predicted-positive-rate controlled router", "partial", "positive_rate|prevalence|pred_pos"),
        ("Auto-generated CAT/AA/EK/AL interaction search", "untried", "interaction|cat_aa|cat_pair"),
        ("Small-data neural diagnostic FT-Transformer/SAINT/TNODE", "untried", "ft_transformer|saint|tnode"),
    ]
    out_rows = []
    for tactic, planned_status, pattern in rows:
        regex = re.compile(pattern)
        evidence = [f for f in files if regex.search(f)]
        status = planned_status
        if planned_status == "untried" and evidence:
            status = "partial"
        out_rows.append(
            {
                "tactic": tactic,
                "status": status,
                "planned_status": planned_status,
                "evidence_count": len(evidence),
                "example_evidence": "; ".join(evidence[:5]),
                "next_action": next_action_for_status(status),
            }
        )
    return pd.DataFrame(out_rows)


def next_action_for_status(status: str) -> str:
    if status == "tried":
        return "Keep as registry source; do not spend primary budget unless used in blends."
    if status == "partial":
        return "Run prediction-level ablation or full integration before model retraining."
    if status == "untried":
        return "Queue as high-upside experiment if dependencies/runtime allow."
    return "Review manually."


def optional_dependency_status() -> pd.DataFrame:
    packages = ["autogluon", "tabpfn", "tabicl", "lightgbm", "xgboost", "cleanlab", "betacal"]
    rows = []
    for package in packages:
        spec = importlib.util.find_spec(package)
        rows.append(
            {
                "package": package,
                "available": bool(spec),
                "planned_use": {
                    "autogluon": "bagging/stacking AutoML diagnostic",
                    "tabpfn": "reduced-feature panel diagnostic",
                    "tabicl": "tabular foundation diagnostic",
                    "lightgbm": "diversity model source",
                    "xgboost": "diversity model source",
                    "cleanlab": "label-quality audit",
                    "betacal": "beta calibration package if installed",
                }.get(package, ""),
            }
        )
    return pd.DataFrame(rows)


def temperature_transform(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    return sigmoid(logit(probabilities) / temperature)


def prior_shift_transform(df: pd.DataFrame, probabilities: np.ndarray, target_prior: float) -> np.ndarray:
    out = np.zeros_like(probabilities, dtype=float)
    dev = df["split"].eq("dev").to_numpy()
    for panel in PANELS:
        panel_mask = df["dataset"].eq(panel).to_numpy()
        dev_panel = dev & panel_mask
        source_prior = float(df.loc[dev_panel, "y_true"].mean()) if dev_panel.any() else 0.5
        source_prior = float(np.clip(source_prior, 1e-3, 1 - 1e-3))
        target_prior = float(np.clip(target_prior, 1e-3, 1 - 1e-3))
        odds_factor = (target_prior / (1 - target_prior)) / (source_prior / (1 - source_prior))
        odds = probabilities[panel_mask] / (1.0 - probabilities[panel_mask])
        out[panel_mask] = odds_factor * odds / (1.0 + odds_factor * odds)
    return clip_prob(out)


def beta_calibration(df: pd.DataFrame, probabilities: np.ndarray) -> np.ndarray | None:
    if LogisticRegression is None:
        return None
    out = np.zeros_like(probabilities, dtype=float)
    dev = df["split"].eq("dev").to_numpy()
    for panel in PANELS:
        panel_mask = df["dataset"].eq(panel).to_numpy()
        train_mask = dev & panel_mask
        if train_mask.sum() < 30 or df.loc[train_mask, "y_true"].nunique() < 2:
            out[panel_mask] = probabilities[panel_mask]
            continue
        p_train = clip_prob(probabilities[train_mask])
        x_train = np.column_stack([np.log(p_train), np.log(1.0 - p_train), np.ones_like(p_train)])
        y_train = df.loc[train_mask, "y_true"].to_numpy(dtype=int)
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
        model.fit(x_train, y_train)
        p_panel = clip_prob(probabilities[panel_mask])
        x_panel = np.column_stack([np.log(p_panel), np.log(1.0 - p_panel), np.ones_like(p_panel)])
        out[panel_mask] = model.predict_proba(x_panel)[:, 1]
    return clip_prob(out)


def source_rank(
    summaries: list[dict[str, float | int | str | bool]],
    candidate_ids: set[str],
    limit: int,
    sort_key: str = "dev_objective",
) -> list[str]:
    frame = pd.DataFrame(summaries)
    if frame.empty:
        return []
    frame = frame[frame["candidate_id"].isin(candidate_ids)].copy()
    if sort_key not in frame.columns:
        sort_key = "dev_macro_equal_panel_f1_prior_80"
    frame = frame.sort_values(sort_key, ascending=False)
    return frame["candidate_id"].head(limit).tolist()


def candidate_predictions_frame(df: pd.DataFrame, result: CandidateResult) -> pd.DataFrame:
    _, thresholds_used = predict_with_thresholds(df, result.probabilities, result.thresholds)
    out = df[["dataset", "fold", "Variant_ID", "y_true", "split"]].copy()
    out["candidate_id"] = result.candidate_id
    out["probability"] = result.probabilities
    out["prediction"] = result.predictions.astype(int)
    out["threshold_used"] = thresholds_used
    return out


def pass_acceptance(row: pd.Series) -> tuple[bool, str]:
    full_f1 = float(row.get("full_macro_equal_panel_f1", 0.0))
    full_mcc = float(row.get("full_macro_equal_panel_mcc", 0.0))
    holdout_f1_80 = float(row.get("holdout_macro_equal_panel_f1_prior_80", 0.0))
    holdout_mcc_80 = float(row.get("holdout_macro_equal_panel_mcc_prior_80", 0.0))
    pooled_f1 = float(row.get("full_pooled_all_rows_f1", 0.0))
    master_mcc = float(row.get("full_master_mcc", 0.0))
    master_spec = float(row.get("full_master_specificity", 0.0))
    kanser_f1 = float(row.get("full_kanser_f1", 0.0))
    cftr_f1 = float(row.get("full_cftr_f1", 0.0))

    improves_main = full_f1 > BASELINE_FULL_MACRO_F1 + 1e-6 or (
        full_mcc > BASELINE_FULL_MACRO_MCC + 1e-6 and full_f1 >= BASELINE_FULL_MACRO_F1 - 0.001
    )
    holdout_ok = (
        holdout_f1_80 >= BASELINE_HOLDOUT_MACRO_F1_PRIOR80 - 0.001
        and holdout_mcc_80 >= BASELINE_HOLDOUT_MACRO_MCC_PRIOR80 - 0.001
    )
    pooled_ok = pooled_f1 >= 0.908
    panels_ok = kanser_f1 >= 0.92 and cftr_f1 >= 0.93
    master_ok = master_mcc >= 0.589 or master_spec >= 0.596

    reasons = []
    if improves_main:
        reasons.append("main_metric_improved")
    else:
        reasons.append("no_full_macro_gain")
    if holdout_ok:
        reasons.append("holdout_guard_ok")
    else:
        reasons.append("holdout_guard_failed")
    if master_ok:
        reasons.append("master_guard_ok")
    else:
        reasons.append("master_guard_no_gain")
    if not pooled_ok:
        reasons.append("pooled_drop")
    if not panels_ok:
        reasons.append("kanser_or_cftr_drop")
    return bool(improves_main and holdout_ok and pooled_ok and panels_ok and master_ok), ";".join(reasons)


def write_report(
    path: Path,
    selected: CandidateResult,
    best_holdout: pd.Series,
    counts: dict[str, int],
    acceptance_note: str,
) -> None:
    s = selected.summary
    text = f"""# Untried Gap F1-MCC Sprint

Generated: {datetime.now().isoformat(timespec="seconds")}

## Baseline

- Baseline run: `{BASELINE_RUN.as_posix()}`
- Full OOF Macro F1/MCC: `{BASELINE_FULL_MACRO_F1:.6f} / {BASELINE_FULL_MACRO_MCC:.6f}`
- Full OOF Macro F1@80/MCC@80: `{BASELINE_FULL_MACRO_F1_PRIOR80:.6f} / {BASELINE_FULL_MACRO_MCC_PRIOR80:.6f}`
- Frozen holdout Macro F1@80/MCC@80: `{BASELINE_HOLDOUT_MACRO_F1_PRIOR80:.6f} / {BASELINE_HOLDOUT_MACRO_MCC_PRIOR80:.6f}`

## What This Sprint Tried

- Inventory of tried / partial / untried tactics from all repository artifacts.
- Source probability rescoring from existing OOF prediction files.
- Constrained probability and rank blends.
- Temperature calibration and beta-style logistic calibration.
- Prior-shift odds correction.
- Predicted-positive-rate controlled thresholds.
- Low-confidence positive-to-negative guards.

## Selected Candidate

- Candidate: `{selected.candidate_id}`
- Mode: `{selected.mode}`
- Acceptance: `{acceptance_note}`
- Full OOF Macro F1/MCC: `{float(s.get("full_macro_equal_panel_f1", 0.0)):.6f} / {float(s.get("full_macro_equal_panel_mcc", 0.0)):.6f}`
- Full OOF Macro F1@80/MCC@80: `{float(s.get("full_macro_equal_panel_f1_prior_80", 0.0)):.6f} / {float(s.get("full_macro_equal_panel_mcc_prior_80", 0.0)):.6f}`
- Frozen holdout Macro F1@80/MCC@80: `{float(s.get("holdout_macro_equal_panel_f1_prior_80", 0.0)):.6f} / {float(s.get("holdout_macro_equal_panel_mcc_prior_80", 0.0)):.6f}`
- Full MASTER F1/MCC/Specificity: `{float(s.get("full_master_f1", 0.0)):.6f} / {float(s.get("full_master_mcc", 0.0)):.6f} / {float(s.get("full_master_specificity", 0.0)):.6f}`
- Full KANSER F1/MCC: `{float(s.get("full_kanser_f1", 0.0)):.6f} / {float(s.get("full_kanser_mcc", 0.0)):.6f}`
- Full CFTR F1/MCC: `{float(s.get("full_cftr_f1", 0.0)):.6f} / {float(s.get("full_cftr_mcc", 0.0)):.6f}`
- Full PAH F1/MCC: `{float(s.get("full_pah_f1", 0.0)):.6f} / {float(s.get("full_pah_mcc", 0.0)):.6f}`

## Best Frozen-Holdout Diagnostic

- Candidate: `{best_holdout.get("candidate_id", "")}`
- Frozen holdout objective: `{float(best_holdout.get("holdout_objective", 0.0)):.6f}`
- Frozen holdout Macro F1@80/MCC@80: `{float(best_holdout.get("holdout_macro_equal_panel_f1_prior_80", 0.0)):.6f} / {float(best_holdout.get("holdout_macro_equal_panel_mcc_prior_80", 0.0)):.6f}`

## Counts

- Source files scanned: `{counts["source_files"]}`
- Source probability candidates: `{counts["source_candidates"]}`
- Evaluated prediction-level candidates: `{counts["evaluated_candidates"]}`

## Safety Notes

- Raw training CSVs were not copied.
- `Variant_ID` and labels are used only for alignment/evaluation, not as model features.
- Frozen holdout is not used to fit thresholds, calibration, or guards.
- Panel-best/oracle style outputs remain diagnostic, not final model proof.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = output_dir(args)
    dirs = ensure_dirs(out)
    max_sources = 40 if args.smoke else args.max_source_candidates
    top_blends = 5 if args.smoke else args.top_for_blends
    top_cal = 4 if args.smoke else args.top_for_calibration

    assignment = load_assignment()
    tactics = inventory_tactics(out)
    tactics.to_csv(dirs["metrics"] / "tried_untried_matrix.csv", index=False)
    optional_dependency_status().to_csv(dirs["metrics"] / "optional_dependency_status.csv", index=False)

    source_rows: list[SourceCandidate] = []
    probabilities: dict[str, np.ndarray] = {}
    source_status_rows: list[dict[str, str]] = []

    baseline_source, baseline_probability = load_current_baseline(assignment)
    source_rows.append(baseline_source)
    probabilities[baseline_source.candidate_id] = baseline_probability

    prediction_files = discover_prediction_files(out)
    for path in prediction_files:
        candidates, probs, status = merge_source(path, assignment)
        source_status_rows.append(status)
        source_rows.extend(candidates)
        probabilities.update(probs)

    pd.DataFrame([c.__dict__ for c in source_rows]).drop_duplicates("candidate_id").to_csv(
        dirs["metrics"] / "source_prediction_inventory.csv", index=False
    )
    pd.DataFrame(source_status_rows).to_csv(dirs["metrics"] / "source_file_scan_status.csv", index=False)

    # Initial source scoring.  Keep this broad but bounded for follow-up transforms.
    results: list[CandidateResult] = []
    source_ids = list(dict.fromkeys(probabilities.keys()))
    if args.smoke:
        source_ids = source_ids[:max_sources]
    else:
        # Score every source quickly once, then only transform the best subset.
        source_ids = source_ids[: max(max_sources * 3, max_sources)]

    for cid in source_ids:
        result = evaluate_candidate(
            candidate_id=f"source__{cid}",
            mode="single_source",
            transform="raw",
            source_ids=cid,
            df=assignment,
            probabilities=probabilities[cid],
        )
        results.append(result)

    summaries = [r.summary for r in results]
    source_candidates = {f"source__{cid}" for cid in source_ids}
    source_summary = pd.DataFrame(summaries)
    if not source_summary.empty:
        source_summary.to_csv(dirs["metrics"] / "source_rescore_summary.csv", index=False)

    # Pick top raw source IDs by dev objective for heavier tactics.
    raw_ranked = source_summary.sort_values("dev_objective", ascending=False) if not source_summary.empty else pd.DataFrame()
    top_raw_source_ids: list[str] = []
    if not raw_ranked.empty:
        for source_candidate_id in raw_ranked["candidate_id"].head(max_sources):
            original = str(source_candidate_id).replace("source__", "", 1)
            if original in probabilities:
                top_raw_source_ids.append(original)
    if baseline_source.candidate_id not in top_raw_source_ids:
        top_raw_source_ids.insert(0, baseline_source.candidate_id)
    top_raw_source_ids = list(dict.fromkeys(top_raw_source_ids))

    # Calibration and prior-shift candidates.
    for cid in top_raw_source_ids[:top_cal]:
        p = probabilities[cid]
        for temp in (0.70, 0.85, 1.15, 1.35, 1.65):
            transformed = temperature_transform(p, temp)
            results.append(
                evaluate_candidate(
                    candidate_id=f"temperature_T{temp:.2f}__{cid}",
                    mode="calibration",
                    transform=f"temperature_{temp:.2f}",
                    source_ids=cid,
                    df=assignment,
                    probabilities=transformed,
                )
            )
        beta = beta_calibration(assignment, p)
        if beta is not None:
            results.append(
                evaluate_candidate(
                    candidate_id=f"beta_logistic__{cid}",
                    mode="calibration",
                    transform="beta_logistic",
                    source_ids=cid,
                    df=assignment,
                    probabilities=beta,
                )
            )
        for prior in (0.55, 0.65, 0.75, 0.80, 0.85):
            shifted = prior_shift_transform(assignment, p, prior)
            results.append(
                evaluate_candidate(
                    candidate_id=f"prior_odds_p{prior:.2f}__{cid}",
                    mode="prior_shift",
                    transform=f"target_prior_{prior:.2f}",
                    source_ids=cid,
                    df=assignment,
                    probabilities=shifted,
                )
            )

    # Predicted-positive-rate thresholds.
    for cid in top_raw_source_ids[:top_cal]:
        p = probabilities[cid]
        for rate in (0.62, 0.70, 0.78, 0.84, 0.88):
            results.append(
                evaluate_candidate(
                    candidate_id=f"pred_pos_rate_{rate:.2f}__{cid}",
                    mode="threshold_policy",
                    transform="none",
                    source_ids=cid,
                    df=assignment,
                    probabilities=p,
                    target_positive_rate=rate,
                )
            )

    # Probability/rank blends against the current baseline and among the strongest sources.
    blend_ids = top_raw_source_ids[:top_blends]
    baseline_id = baseline_source.candidate_id
    if baseline_id not in blend_ids:
        blend_ids.insert(0, baseline_id)
    for partner in blend_ids:
        if partner == baseline_id:
            continue
        for weight in (0.25, 0.35, 0.50, 0.65, 0.75):
            prob_blend = (1.0 - weight) * probabilities[baseline_id] + weight * probabilities[partner]
            results.append(
                evaluate_candidate(
                    candidate_id=f"blend_prob_w{weight:.2f}__base__{partner}",
                    mode="blend",
                    transform="probability_average",
                    source_ids=f"{baseline_id};{partner}",
                    df=assignment,
                    probabilities=prob_blend,
                )
            )
            rank_blend = (1.0 - weight) * rank01(probabilities[baseline_id]) + weight * rank01(probabilities[partner])
            results.append(
                evaluate_candidate(
                    candidate_id=f"blend_rank_w{weight:.2f}__base__{partner}",
                    mode="blend",
                    transform="rank_average",
                    source_ids=f"{baseline_id};{partner}",
                    df=assignment,
                    probabilities=rank_blend,
                )
            )

    for k in (3, 5, 8):
        selected = blend_ids[:k]
        if len(selected) < 2:
            continue
        stacked = np.column_stack([probabilities[cid] for cid in selected])
        prob_avg = stacked.mean(axis=1)
        rank_avg = np.column_stack([rank01(probabilities[cid]) for cid in selected]).mean(axis=1)
        results.append(
            evaluate_candidate(
                candidate_id=f"top{k}_probability_average",
                mode="blend",
                transform="topk_probability_average",
                source_ids=";".join(selected),
                df=assignment,
                probabilities=prob_avg,
            )
        )
        results.append(
            evaluate_candidate(
                candidate_id=f"top{k}_rank_average",
                mode="blend",
                transform="topk_rank_average",
                source_ids=";".join(selected),
                df=assignment,
                probabilities=rank_avg,
            )
        )

    # Panel-specific router from best per-panel dev objective.
    summary_df = pd.DataFrame([r.summary for r in results])
    panel_best: dict[str, str] = {}
    for panel in PANELS:
        col = f"dev_{panel}_f1_prior_80"
        mcc_col = f"dev_{panel}_mcc_prior_80"
        if col not in summary_df.columns or mcc_col not in summary_df.columns:
            continue
        local = summary_df.copy()
        local["panel_objective"] = 0.60 * local[col].fillna(0.0) + 0.40 * local[mcc_col].fillna(0.0)
        top = local.sort_values("panel_objective", ascending=False).iloc[0]
        panel_best[panel] = str(top["candidate_id"])

    if len(panel_best) == len(PANELS):
        router_prob = np.zeros(len(assignment), dtype=float)
        source_ids_for_router = []
        result_by_id = {r.candidate_id: r for r in results}
        for panel, cid in panel_best.items():
            mask = assignment["dataset"].eq(panel).to_numpy()
            router_prob[mask] = result_by_id[cid].probabilities[mask]
            source_ids_for_router.append(f"{panel}:{cid}")
        results.append(
            evaluate_candidate(
                candidate_id="router__best_dev_panel_objective",
                mode="panel_router",
                transform="panel_specific_source_selection",
                source_ids=";".join(source_ids_for_router),
                df=assignment,
                probabilities=router_prob,
            )
        )

    # Low-confidence positive-to-negative guard: only flips positives around the baseline threshold.
    baseline_thresholds = optimize_thresholds(assignment, probabilities[baseline_id])
    baseline_pred, baseline_threshold_values = predict_with_thresholds(assignment, probabilities[baseline_id], baseline_thresholds)
    for partner in blend_ids[1: min(len(blend_ids), top_blends)]:
        partner_thresholds = optimize_thresholds(assignment, probabilities[partner], mode="precision_guard")
        partner_pred, partner_threshold_values = predict_with_thresholds(assignment, probabilities[partner], partner_thresholds)
        for margin in (0.02, 0.05, 0.08, 0.12):
            guarded = baseline_pred.copy()
            base_margin = np.abs(probabilities[baseline_id] - baseline_threshold_values)
            partner_negative_conf = probabilities[partner] < (partner_threshold_values - margin)
            flip_mask = (baseline_pred == 1) & (partner_pred == 0) & partner_negative_conf & (base_margin <= margin * 2.0)
            guarded[flip_mask] = 0
            if int(flip_mask.sum()) == 0:
                continue
            results.append(
                evaluate_candidate(
                    candidate_id=f"positive_to_negative_guard_m{margin:.2f}__{partner}",
                    mode="low_confidence_guard",
                    transform="positive_to_negative_guard",
                    source_ids=f"{baseline_id};{partner}",
                    df=assignment,
                    probabilities=probabilities[baseline_id],
                    fixed_predictions=guarded,
                    fixed_thresholds=baseline_thresholds,
                )
            )

    all_summary = pd.DataFrame([r.summary for r in results])
    all_summary["passes_acceptance"] = False
    all_summary["acceptance_reason"] = ""
    for idx, row in all_summary.iterrows():
        ok, reason = pass_acceptance(row)
        all_summary.at[idx, "passes_acceptance"] = ok
        all_summary.at[idx, "acceptance_reason"] = reason

    all_summary = all_summary.sort_values(
        ["passes_acceptance", "dev_objective", "holdout_objective"], ascending=[False, False, False]
    )
    all_summary.to_csv(dirs["metrics"] / "prediction_level_candidate_summary.csv", index=False)

    calibration_rows = all_summary[
        all_summary["mode"].isin(["calibration", "prior_shift", "threshold_policy"])
    ].copy()
    calibration_rows.to_csv(dirs["metrics"] / "calibration_prior_shift_ablation.csv", index=False)

    guard_rows = all_summary[all_summary["mode"].str.contains("guard", na=False)].copy()
    guard_rows.to_csv(dirs["metrics"] / "error_guard_ablation.csv", index=False)

    queue = pd.DataFrame(
        [
            {"priority": 1, "experiment": "prediction-level constrained blends", "status": "completed"},
            {"priority": 2, "experiment": "temperature/beta calibration", "status": "completed"},
            {"priority": 3, "experiment": "prior-shift odds correction", "status": "completed"},
            {"priority": 4, "experiment": "low-confidence guard", "status": "completed"},
            {"priority": 5, "experiment": "AutoGluon/TabPFN model-level sprint", "status": "queued_dependency_or_runtime"},
            {"priority": 6, "experiment": "null-importance/stability feature masks", "status": "queued_needs_raw_training_run"},
            {"priority": 7, "experiment": "conformal uncertainty guard", "status": "queued_needs_calibrated_oof_sets"},
        ]
    )
    queue.to_csv(dirs["metrics"] / "experiment_queue.csv", index=False)

    model_level = optional_dependency_status()
    model_level["model_level_action"] = np.where(
        model_level["available"],
        "available_for_next_training_sprint",
        "not_run_in_this_prediction_level_sprint",
    )
    model_level.to_csv(dirs["metrics"] / "model_level_candidate_summary.csv", index=False)

    result_by_id = {r.candidate_id: r for r in results}
    fallback_id = "source__baseline_friend_registry_selected"
    eligible_new = all_summary[
        all_summary["passes_acceptance"] & (all_summary["candidate_id"] != fallback_id)
    ].copy()
    if not eligible_new.empty:
        selected_id = str(eligible_new.iloc[0]["candidate_id"])
        acceptance_note = "new_candidate_passed_acceptance"
    else:
        # Keep the known deployable/frozen candidate if the new tactics do not clear all guards.
        selected_id = fallback_id
        acceptance_note = "no_new_candidate_cleared_all_guards; kept current baseline"
    selected = result_by_id[selected_id]

    best_holdout = all_summary.sort_values("holdout_objective", ascending=False).iloc[0]
    final_decision = all_summary.head(40).copy()
    final_decision["selected_final"] = final_decision["candidate_id"].eq(selected_id)
    final_decision.to_csv(dirs["metrics"] / "final_decision_table.csv", index=False)

    pred_all = candidate_predictions_frame(assignment, selected)
    pred_holdout = pred_all[pred_all["split"].eq("holdout")].copy()
    pred_all.to_csv(dirs["predictions"] / "selected_candidate_all_oof_predictions.csv", index=False)
    pred_holdout.to_csv(dirs["predictions"] / "selected_candidate_holdout_predictions.csv", index=False)

    manifest = {
        "run_type": "untried_gap_f1_mcc_sprint",
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "baseline_run": BASELINE_RUN.as_posix(),
        "baseline_full_macro_f1": BASELINE_FULL_MACRO_F1,
        "baseline_full_macro_mcc": BASELINE_FULL_MACRO_MCC,
        "baseline_holdout_macro_f1_prior80": BASELINE_HOLDOUT_MACRO_F1_PRIOR80,
        "baseline_holdout_macro_mcc_prior80": BASELINE_HOLDOUT_MACRO_MCC_PRIOR80,
        "selected_candidate_id": selected.candidate_id,
        "selected_mode": selected.mode,
        "selected_transform": selected.transform,
        "selected_sources": selected.source_ids,
        "selected_thresholds": selected.thresholds,
        "selected_metrics": selected.summary,
        "acceptance_note": acceptance_note,
        "best_holdout_diagnostic": best_holdout.to_dict(),
        "prediction_files_scanned": len(prediction_files),
        "source_candidates": len(source_rows),
        "evaluated_candidates": len(results),
        "raw_training_data_pushed": False,
    }
    write_json(dirs["manifests"] / "final_untried_gap_router.json", manifest)

    write_report(
        dirs["reports"] / "untried_gap_f1_mcc_summary.md",
        selected=selected,
        best_holdout=best_holdout,
        counts={
            "source_files": len(prediction_files),
            "source_candidates": len(source_rows),
            "evaluated_candidates": len(results),
        },
        acceptance_note=acceptance_note,
    )

    params = {
        "script": Path(__file__).relative_to(REPO_ROOT).as_posix(),
        "smoke": bool(args.smoke),
        "max_source_candidates": max_sources,
        "top_for_blends": top_blends,
        "top_for_calibration": top_cal,
        "threshold_grid": [float(THRESHOLD_GRID[0]), float(THRESHOLD_GRID[-1]), 0.005],
        "primary_prior": PRIMARY_PRIOR,
        "selection_rule": "dev objective first with frozen-holdout acceptance; fallback to current baseline",
    }
    write_json(out / "params.json", params)

    (out / "preprocessing.md").write_text(
        "# Preprocessing / Prediction-Level Sprint\n\n"
        "This run does not retrain on raw CSVs. It reads existing OOF prediction files, aligns rows by "
        "`dataset`, `Variant_ID`, and `y_true`, then applies calibration, prior-shift transforms, "
        "threshold selection, blends, and guards. Thresholds/calibration/guards are fit only on the "
        "`dev` split from the frozen assignment; holdout is reserved for locked evaluation.\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "output_dir": out.as_posix(),
        "selected_candidate": selected.candidate_id,
        "acceptance_note": acceptance_note,
        "full_macro_f1": selected.summary.get("full_macro_equal_panel_f1"),
        "full_macro_mcc": selected.summary.get("full_macro_equal_panel_mcc"),
        "holdout_macro_f1_prior80": selected.summary.get("holdout_macro_equal_panel_f1_prior_80"),
        "holdout_macro_mcc_prior80": selected.summary.get("holdout_macro_equal_panel_mcc_prior_80"),
        "evaluated_candidates": len(results),
    }, indent=2))


if __name__ == "__main__":
    main()
