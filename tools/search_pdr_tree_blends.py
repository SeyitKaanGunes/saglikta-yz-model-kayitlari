from __future__ import annotations

import argparse
import ast
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDR_ROOT = ROOT / "pdr_artifacts"
DEFAULT_TREE_RUNS = {
    "xgboost_28_05": ROOT / "xgboost" / "seyitkaangunes_28.05.2026-00.35" / "cv_predictions.csv",
    "extratrees_28_05": ROOT / "extratrees" / "seyitkaangunes_28.05.2026-00.40" / "cv_predictions.csv",
    "randomforest_28_05": ROOT / "randomforest" / "seyitkaangunes_28.05.2026-00.45" / "cv_predictions.csv",
}
DEFAULT_EXCLUDE_MODELS = {"majority_all_pathogenic_baseline"}
REPORTED_BASELINE_CANDIDATE = "pdr_reported_selected_00_58_fn0"
PANEL_ORDER = ["CFTR", "KANSER", "MASTER", "PAH"]
PRIOR_POSITIVE_RATE = 0.80


@dataclass(frozen=True)
class SearchConfig:
    pair_step: float
    triple_step: float
    max_sources: int
    threshold_grid_size: int
    objective: str
    keep_fn_cap: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search PDR OOF model blends with additional tree-model OOF sources."
    )
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--pdr-root", default=str(DEFAULT_PDR_ROOT))
    parser.add_argument(
        "--output-root",
        default=str(ROOT / "ensemble"),
        help="Directory where the run folder will be written.",
    )
    parser.add_argument(
        "--tree-run",
        action="append",
        default=None,
        help="Extra tree source as name=path/to/cv_predictions.csv. Can be repeated.",
    )
    parser.add_argument("--pair-step", type=float, default=0.05)
    parser.add_argument("--triple-step", type=float, default=0.10)
    parser.add_argument("--max-sources", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--threshold-grid-size", type=int, default=401)
    parser.add_argument(
        "--objective",
        default="f1_prior_80",
        choices=["f1_prior_80", "mcc_prior_80", "f1", "mcc"],
    )
    parser.add_argument(
        "--allow-fn-increase",
        action="store_true",
        help="If omitted, selected candidates must keep each panel FN <= selected PDR baseline FN.",
    )
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def parse_tree_runs(values: list[str] | None) -> dict[str, Path]:
    runs = dict(DEFAULT_TREE_RUNS)
    if not values:
        return runs

    for value in values:
        if "=" not in value:
            raise ValueError(f"--tree-run must be name=path, got: {value}")
        name, raw_path = value.split("=", 1)
        slug = safe_slug(name)
        if not slug:
            raise ValueError(f"Invalid tree run name: {name}")
        path = Path(raw_path)
        if not path.is_absolute():
            path = ROOT / path
        runs[slug] = path
    return runs


def load_pdr_long(pdr_root: Path) -> pd.DataFrame:
    path = pdr_root / "tables" / "pdr_normalized_oof_predictions_all_candidates.csv"
    df = pd.read_csv(path)
    required = {"model_id", "panel", "fold", "variant_id", "y_true", "y_prob", "y_pred"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    df = df.copy()
    df["panel"] = df["panel"].astype(str).str.upper()
    df["variant_id"] = df["variant_id"].astype(str)
    df["y_true"] = df["y_true"].astype(int)
    df["y_prob"] = pd.to_numeric(df["y_prob"], errors="coerce")
    df["y_pred"] = pd.to_numeric(df["y_pred"], errors="coerce")
    return df


def pivot_pdr_probabilities(pdr_long: pd.DataFrame, exclude_models: set[str]) -> tuple[pd.DataFrame, list[str]]:
    usable = pdr_long[pdr_long["y_prob"].notna() & ~pdr_long["model_id"].isin(exclude_models)].copy()
    keys = ["panel", "fold", "variant_id", "y_true"]
    wide = usable.pivot_table(index=keys, columns="model_id", values="y_prob", aggfunc="first").reset_index()
    model_cols = [col for col in wide.columns if col not in keys]
    if not model_cols:
        raise ValueError("No usable PDR probability model columns found.")
    if wide[model_cols].isna().any().any():
        missing_cols = wide[model_cols].columns[wide[model_cols].isna().any()].tolist()
        raise ValueError(f"PDR probability table has missing values in: {missing_cols}")
    return wide, model_cols


def load_tree_source(name: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    required = {"dataset", "fold", "Variant_ID", "y_true", "y_prob"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    out = df[["dataset", "fold", "Variant_ID", "y_true", "y_prob"]].copy()
    out = out.rename(
        columns={
            "dataset": "panel",
            "Variant_ID": "variant_id",
            "y_prob": name,
        }
    )
    out["panel"] = out["panel"].astype(str).str.upper()
    out["variant_id"] = out["variant_id"].astype(str)
    out["y_true"] = out["y_true"].astype(int)
    out[name] = pd.to_numeric(out[name], errors="coerce")
    if out[name].isna().any():
        raise ValueError(f"{path} has NaN probabilities after numeric conversion.")
    return out


def add_tree_sources(wide: pd.DataFrame, tree_runs: dict[str, Path]) -> tuple[pd.DataFrame, list[str]]:
    merged = wide.copy()
    tree_cols: list[str] = []
    keys = ["panel", "fold", "variant_id", "y_true"]
    for name, path in tree_runs.items():
        source = load_tree_source(name, path)
        before_rows = len(merged)
        merged = merged.merge(source, on=keys, how="inner", validate="one_to_one")
        if len(merged) != before_rows:
            raise ValueError(
                f"Tree source {name} changed aligned row count from {before_rows} to {len(merged)}."
            )
        tree_cols.append(name)
    return merged, tree_cols


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def specificity_from_counts(tn: int, fp: int) -> float:
    return float(tn / (tn + fp)) if (tn + fp) else 0.0


def precision_prior_from_rates(recall: float, specificity: float, positive_rate: float) -> float:
    numerator = recall * positive_rate
    denominator = numerator + (1.0 - specificity) * (1.0 - positive_rate)
    return float(numerator / denominator) if denominator > 0 else 0.0


def f1_from_precision_recall(precision: float, recall: float) -> float:
    denominator = precision + recall
    return float(2.0 * precision * recall / denominator) if denominator > 0 else 0.0


def mcc_prior_from_rates(recall: float, specificity: float, positive_rate: float) -> float:
    tp = recall * positive_rate
    fn = (1.0 - recall) * positive_rate
    tn = specificity * (1.0 - positive_rate)
    fp = (1.0 - specificity) * (1.0 - positive_rate)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / denominator) if denominator > 0 else 0.0


def metric_row(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    threshold: float | str,
    positive_rate: float = PRIOR_POSITIVE_RATE,
) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    specificity = specificity_from_counts(tn, fp)
    precision_prior = precision_prior_from_rates(recall, specificity, positive_rate)
    f1_prior = f1_from_precision_recall(precision_prior, recall)
    mcc_prior = mcc_prior_from_rates(recall, specificity, positive_rate)

    return {
        "rows": int(len(y_true)),
        "threshold": threshold,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": recall,
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "precision_prior_80": precision_prior,
        "f1_prior_80": f1_prior,
        "mcc_prior_80": mcc_prior,
        "specificity_prior_80": specificity,
        "recall_prior_80": recall,
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def candidate_thresholds(y_prob: np.ndarray, grid_size: int) -> np.ndarray:
    clean = np.asarray(y_prob, dtype=float)
    quantiles = np.linspace(0.0, 1.0, max(grid_size, 3))
    values = np.quantile(clean, quantiles)
    return np.unique(np.concatenate([np.array([0.0, 0.5, 1.0]), values]))


def score_at_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    objective: str,
    grid_size: int,
    max_fn: int | None = None,
) -> dict[str, Any]:
    thresholds = candidate_thresholds(y_prob, grid_size)
    pred = y_prob[:, None] >= thresholds[None, :]
    positives = y_true.astype(bool)[:, None]
    negatives = ~positives

    tp = np.sum(pred & positives, axis=0).astype(float)
    fp = np.sum(pred & negatives, axis=0).astype(float)
    fn = np.sum((~pred) & positives, axis=0).astype(float)
    tn = np.sum((~pred) & negatives, axis=0).astype(float)

    with np.errstate(divide="ignore", invalid="ignore"):
        accuracy = (tp + tn) / len(y_true)
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        specificity = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0)
        f1 = np.divide(
            2.0 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) > 0,
        )
        balanced_accuracy = (recall + specificity) / 2.0
        mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.divide(tp * tn - fp * fn, mcc_den, out=np.zeros_like(tp), where=mcc_den > 0)

        prior_precision_num = recall * PRIOR_POSITIVE_RATE
        prior_precision_den = prior_precision_num + (1.0 - specificity) * (1.0 - PRIOR_POSITIVE_RATE)
        precision_prior = np.divide(
            prior_precision_num,
            prior_precision_den,
            out=np.zeros_like(recall),
            where=prior_precision_den > 0,
        )
        f1_prior = np.divide(
            2.0 * precision_prior * recall,
            precision_prior + recall,
            out=np.zeros_like(recall),
            where=(precision_prior + recall) > 0,
        )

        prior_tp = recall * PRIOR_POSITIVE_RATE
        prior_fn = (1.0 - recall) * PRIOR_POSITIVE_RATE
        prior_tn = specificity * (1.0 - PRIOR_POSITIVE_RATE)
        prior_fp = (1.0 - specificity) * (1.0 - PRIOR_POSITIVE_RATE)
        prior_den = np.sqrt(
            (prior_tp + prior_fp)
            * (prior_tp + prior_fn)
            * (prior_tn + prior_fp)
            * (prior_tn + prior_fn)
        )
        mcc_prior = np.divide(
            prior_tp * prior_tn - prior_fp * prior_fn,
            prior_den,
            out=np.zeros_like(recall),
            where=prior_den > 0,
        )

    metric_arrays = {
        "f1_prior_80": f1_prior,
        "mcc_prior_80": mcc_prior,
        "f1": f1,
        "mcc": mcc,
    }
    primary = metric_arrays[objective].copy()
    if max_fn is not None:
        eligible = fn <= float(max_fn)
        if not np.any(eligible):
            raise ValueError(f"No threshold satisfies max_fn={max_fn}")
        primary = np.where(eligible, primary, -np.inf)
    order = np.lexsort(
        (
            -fp,
            -fn,
            specificity,
            mcc_prior,
            f1_prior,
            primary,
        )
    )
    best_idx = int(order[-1])
    return {
        "rows": int(len(y_true)),
        "threshold": float(thresholds[best_idx]),
        "tn": int(tn[best_idx]),
        "fp": int(fp[best_idx]),
        "fn": int(fn[best_idx]),
        "tp": int(tp[best_idx]),
        "accuracy": float(accuracy[best_idx]),
        "balanced_accuracy": float(balanced_accuracy[best_idx]),
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "specificity": float(specificity[best_idx]),
        "f1": float(f1[best_idx]),
        "mcc": float(mcc[best_idx]),
        "precision_prior_80": float(precision_prior[best_idx]),
        "f1_prior_80": float(f1_prior[best_idx]),
        "mcc_prior_80": float(mcc_prior[best_idx]),
        "specificity_prior_80": float(specificity[best_idx]),
        "recall_prior_80": float(recall[best_idx]),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def selected_pdr_baseline_rows(pdr_long: pd.DataFrame, model_id: str = "selected_00_58_fn0") -> pd.DataFrame:
    selected = pdr_long[pdr_long["model_id"].eq(model_id)].copy()
    if selected.empty:
        raise ValueError(f"Could not find selected PDR model_id={model_id}")
    rows: list[dict[str, Any]] = []
    for panel, group in selected.groupby("panel"):
        y_true = group["y_true"].to_numpy(dtype=int)
        y_prob = group["y_prob"].to_numpy(dtype=float)
        y_pred = group["y_pred"].fillna(0).to_numpy(dtype=int)
        threshold_values = sorted({float(value) for value in pd.to_numeric(group["threshold"], errors="coerce").dropna()})
        threshold_repr = ";".join(f"{value:.12g}" for value in threshold_values)
        row = {
            "panel": panel,
            "candidate": model_id,
            "weights_json": json.dumps({model_id: 1.0}, sort_keys=True),
            "source_count": 1,
            "selection": "pdr_reported_selected",
        }
        row.update(metric_row(y_true, y_prob, y_pred, threshold_repr))
        rows.append(row)
    return pd.DataFrame(rows)


def weight_grid(source_count: int, step: float) -> list[tuple[float, ...]]:
    units = round(1.0 / step)
    if abs(units * step - 1.0) > 1e-9:
        raise ValueError(f"Step must divide 1.0 exactly, got {step}")
    unit_count = int(units)
    if source_count == 1:
        return [(1.0,)]
    if source_count == 2:
        return [(i * step, (unit_count - i) * step) for i in range(1, unit_count)]
    if source_count == 3:
        weights: list[tuple[float, ...]] = []
        for first in range(1, unit_count):
            for second in range(1, unit_count - first):
                third = unit_count - first - second
                if third > 0:
                    weights.append((first * step, second * step, third * step))
        return weights
    raise ValueError(f"Unsupported source_count: {source_count}")


def candidate_specs(source_cols: list[str], config: SearchConfig) -> list[tuple[str, dict[str, float]]]:
    specs: list[tuple[str, dict[str, float]]] = []
    for source in source_cols:
        specs.append((source, {source: 1.0}))

    if config.max_sources >= 2:
        for left, right in combinations(source_cols, 2):
            for weights in weight_grid(2, config.pair_step):
                payload = {left: weights[0], right: weights[1]}
                label = "+".join(f"{name}:{weight:.2f}" for name, weight in payload.items())
                specs.append((label, payload))

    if config.max_sources >= 3:
        for sources in combinations(source_cols, 3):
            for weights in weight_grid(3, config.triple_step):
                payload = {source: weight for source, weight in zip(sources, weights)}
                label = "+".join(f"{name}:{weight:.2f}" for name, weight in payload.items())
                specs.append((label, payload))

    return specs


def apply_weights(group: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    y_prob = np.zeros(len(group), dtype=float)
    for source, weight in weights.items():
        y_prob += group[source].to_numpy(dtype=float) * float(weight)
    return y_prob


def evaluate_panel_candidates(
    wide: pd.DataFrame,
    source_cols: list[str],
    config: SearchConfig,
    max_fn_by_panel: dict[str, int] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    specs = candidate_specs(source_cols, config)
    for panel, group in wide.groupby("panel", sort=False):
        y_true = group["y_true"].to_numpy(dtype=int)
        max_fn = max_fn_by_panel.get(panel) if max_fn_by_panel else None
        for label, weights in specs:
            y_prob = apply_weights(group, weights)
            row = {
                "panel": panel,
                "candidate": label,
                "weights_json": json.dumps(weights, sort_keys=True),
                "source_count": len(weights),
                "selection": "search_candidate",
            }
            row.update(score_at_best_threshold(y_true, y_prob, config.objective, config.threshold_grid_size, max_fn))
            rows.append(row)
    return pd.DataFrame(rows)


def select_panel_best(
    candidate_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    config: SearchConfig,
) -> pd.DataFrame:
    baseline_fn = baseline_df.set_index("panel")["fn"].to_dict()
    working = candidate_df.copy()
    if config.keep_fn_cap:
        working = working[working.apply(lambda row: row["fn"] <= baseline_fn.get(row["panel"], math.inf), axis=1)]
    if working.empty:
        raise ValueError("No candidates left after FN cap.")

    sort_cols = ["panel", config.objective, "f1_prior_80", "mcc_prior_80", "specificity", "fn", "fp"]
    ascending = [True, False, False, False, False, True, True]
    selected = (
        working.sort_values(sort_cols, ascending=ascending)
        .groupby("panel", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    selected["selection_policy"] = "selected_tree_blend_fn_capped" if config.keep_fn_cap else "selected_tree_blend"
    return selected


def summarize_scope(rows: pd.DataFrame, scope: str) -> dict[str, Any]:
    if scope == "macro_equal_panel":
        metric_cols = [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "mcc",
            "precision_prior_80",
            "f1_prior_80",
            "mcc_prior_80",
            "specificity_prior_80",
            "recall_prior_80",
            "pr_auc",
            "roc_auc",
        ]
        out: dict[str, Any] = {
            "scope": scope,
            "rows": int(rows["rows"].sum()),
            "tn": int(rows["tn"].sum()),
            "fp": int(rows["fp"].sum()),
            "fn": int(rows["fn"].sum()),
            "tp": int(rows["tp"].sum()),
        }
        for col in metric_cols:
            out[col] = float(rows[col].mean())
        return out
    if scope == "pooled_all_rows":
        y_true = np.concatenate(rows["y_true_array"].to_list())
        y_prob = np.concatenate(rows["y_prob_array"].to_list())
        y_pred = np.concatenate(rows["y_pred_array"].to_list())
        out = {"scope": scope}
        out.update(metric_row(y_true, y_prob, y_pred, "panel_selected"))
        return out
    raise ValueError(scope)


def selected_predictions(
    wide: pd.DataFrame,
    selected: pd.DataFrame,
    reported_baseline_pred: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred_parts: list[pd.DataFrame] = []
    selected_with_arrays: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        panel = row["panel"]
        if row["candidate"] == REPORTED_BASELINE_CANDIDATE:
            base_group = reported_baseline_pred[reported_baseline_pred["panel"].eq(panel)].copy()
            y_true = base_group["y_true"].to_numpy(dtype=int)
            y_prob = base_group["blend_y_prob"].to_numpy(dtype=float)
            y_pred = base_group["blend_y_pred"].to_numpy(dtype=int)
            base_group["candidate"] = row["candidate"]
            base_group["weights_json"] = row["weights_json"]
            pred_parts.append(base_group)

            row_dict = row.to_dict()
            row_dict["y_true_array"] = y_true
            row_dict["y_prob_array"] = y_prob
            row_dict["y_pred_array"] = y_pred
            selected_with_arrays.append(row_dict)
            continue

        weights = ast.literal_eval(row["weights_json"])
        group = wide[wide["panel"].eq(panel)].copy()
        y_prob = apply_weights(group, weights)
        threshold = float(row["threshold"])
        y_pred = (y_prob >= threshold).astype(int)

        payload = group[["panel", "fold", "variant_id", "y_true"]].copy()
        payload["blend_y_prob"] = y_prob
        payload["blend_y_pred"] = y_pred
        payload["threshold"] = threshold
        payload["candidate"] = row["candidate"]
        payload["weights_json"] = row["weights_json"]
        pred_parts.append(payload)

        row_dict = row.to_dict()
        row_dict["y_true_array"] = group["y_true"].to_numpy(dtype=int)
        row_dict["y_prob_array"] = y_prob
        row_dict["y_pred_array"] = y_pred
        selected_with_arrays.append(row_dict)

    return pd.concat(pred_parts, ignore_index=True), pd.DataFrame(selected_with_arrays)


def baseline_predictions(
    pdr_long: pd.DataFrame,
    model_id: str = "selected_00_58_fn0",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = pdr_long[pdr_long["model_id"].eq(model_id)].copy()
    pred_parts: list[pd.DataFrame] = []
    rows_with_arrays: list[dict[str, Any]] = []
    for panel, group in selected.groupby("panel"):
        group = group.copy()
        y_true = group["y_true"].to_numpy(dtype=int)
        y_prob = group["y_prob"].to_numpy(dtype=float)
        y_pred = group["y_pred"].fillna(0).to_numpy(dtype=int)
        threshold_values = sorted({float(value) for value in pd.to_numeric(group["threshold"], errors="coerce").dropna()})
        threshold_repr = ";".join(f"{value:.12g}" for value in threshold_values)

        payload = group[["panel", "fold", "variant_id", "y_true"]].copy()
        payload["blend_y_prob"] = y_prob
        payload["blend_y_pred"] = y_pred
        payload["threshold"] = threshold_repr
        payload["candidate"] = model_id
        payload["weights_json"] = json.dumps({model_id: 1.0}, sort_keys=True)
        pred_parts.append(payload)

        row = {
            "panel": panel,
            "candidate": model_id,
            "weights_json": json.dumps({model_id: 1.0}, sort_keys=True),
            "source_count": 1,
            "selection": "pdr_reported_selected",
        }
        row.update(metric_row(y_true, y_prob, y_pred, threshold_repr))
        row["y_true_array"] = y_true
        row["y_prob_array"] = y_prob
        row["y_pred_array"] = y_pred
        rows_with_arrays.append(row)

    return pd.concat(pred_parts, ignore_index=True), pd.DataFrame(rows_with_arrays)


def reported_baseline_candidates(baseline_panels: pd.DataFrame) -> pd.DataFrame:
    candidates = baseline_panels.copy()
    candidates["candidate"] = REPORTED_BASELINE_CANDIDATE
    candidates["weights_json"] = json.dumps({"selected_00_58_fn0": 1.0}, sort_keys=True)
    candidates["source_count"] = 1
    candidates["selection"] = "reported_baseline_candidate"
    return candidates


def summary_rows(label: str, panel_rows_with_arrays: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope in ["pooled_all_rows", "macro_equal_panel"]:
        row = {"model_id": label}
        row.update(summarize_scope(panel_rows_with_arrays, scope))
        rows.append(row)
    return rows


def write_notes(
    run_dir: Path,
    run_id: str,
    source_cols: list[str],
    tree_runs: dict[str, Path],
    baseline_summary: pd.DataFrame,
    selected_summary: pd.DataFrame,
    baseline_panels: pd.DataFrame,
    selected_panels: pd.DataFrame,
    config: SearchConfig,
) -> None:
    macro_base = baseline_summary[baseline_summary["scope"].eq("macro_equal_panel")].iloc[0]
    macro_sel = selected_summary[selected_summary["scope"].eq("macro_equal_panel")].iloc[0]
    delta_f1 = float(macro_sel["f1_prior_80"] - macro_base["f1_prior_80"])
    delta_mcc = float(macro_sel["mcc_prior_80"] - macro_base["mcc_prior_80"])

    def markdown_table(df: pd.DataFrame) -> str:
        cols = [str(col) for col in df.columns]
        rows = [[str(value) for value in row] for row in df.to_numpy().tolist()]
        widths = [max([len(col)] + [len(row[idx]) for row in rows]) for idx, col in enumerate(cols)]

        def fmt(values: list[str]) -> str:
            return "| " + " | ".join(values[idx].ljust(widths[idx]) for idx in range(len(values))) + " |"

        separator = "| " + " | ".join("-" * width for width in widths) + " |"
        return "\n".join([fmt(cols), separator, *[fmt(row) for row in rows]])

    def panel_table(df: pd.DataFrame) -> str:
        cols = ["panel", "candidate", "threshold", "f1_prior_80", "mcc_prior_80", "f1", "mcc", "specificity", "fp", "fn"]
        out = df[cols].copy()
        for col in ["threshold", "f1_prior_80", "mcc_prior_80", "f1", "mcc", "specificity"]:
            out[col] = out[col].map(lambda value: f"{float(value):.4f}" if isinstance(value, (int, float)) else str(value))
        return markdown_table(out)

    notes = f"""# PDR + tree blend search - {run_id}

## Aim
Blend the PDR OOF candidate probabilities with additional tree-model OOF sources and select panel-specific operating points.

## Search setup
- Objective: `{config.objective}`
- Positive prior used for prior-adjusted metrics: `{PRIOR_POSITIVE_RATE:.2f}`
- FN cap against selected PDR baseline: `{config.keep_fn_cap}`
- Max sources per blend: `{config.max_sources}`
- Pair step: `{config.pair_step}`
- Triple step: `{config.triple_step}`
- Threshold grid size: `{config.threshold_grid_size}`

## Sources
{chr(10).join(f"- `{source}`" for source in source_cols)}

## Tree run files
{chr(10).join(f"- `{name}`: `{path}`" for name, path in tree_runs.items())}

## Macro result
- Baseline selected PDR F1@80: `{float(macro_base['f1_prior_80']):.6f}`
- Tree-blend selected F1@80: `{float(macro_sel['f1_prior_80']):.6f}`
- Delta F1@80: `{delta_f1:+.6f}`
- Baseline selected PDR MCC@80: `{float(macro_base['mcc_prior_80']):.6f}`
- Tree-blend selected MCC@80: `{float(macro_sel['mcc_prior_80']):.6f}`
- Delta MCC@80: `{delta_mcc:+.6f}`

## Baseline panels
{panel_table(baseline_panels)}

## Selected tree-blend panels
{panel_table(selected_panels)}

## Output files
- `pdr_tree_candidate_scores.csv`
- `pdr_tree_selected_panel_blends.csv`
- `pdr_tree_selected_predictions.csv`
- `pdr_tree_model_comparison_summary.csv`
- `pdr_tree_baseline_panel_metrics.csv`
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}_pdr_tree_blend"
    run_dir = Path(args.output_root) / run_id
    if run_dir.exists():
        raise FileExistsError(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    config = SearchConfig(
        pair_step=args.pair_step,
        triple_step=args.triple_step,
        max_sources=args.max_sources,
        threshold_grid_size=args.threshold_grid_size,
        objective=args.objective,
        keep_fn_cap=not args.allow_fn_increase,
    )
    tree_runs = parse_tree_runs(args.tree_run)
    pdr_long = load_pdr_long(Path(args.pdr_root))
    wide, pdr_cols = pivot_pdr_probabilities(pdr_long, DEFAULT_EXCLUDE_MODELS)
    wide, tree_cols = add_tree_sources(wide, tree_runs)
    source_cols = [*pdr_cols, *tree_cols]
    wide["panel"] = pd.Categorical(wide["panel"], PANEL_ORDER, ordered=True)
    wide = wide.sort_values(["panel", "fold", "variant_id"]).reset_index(drop=True)
    wide["panel"] = wide["panel"].astype(str)

    baseline_pred, baseline_panels_with_arrays = baseline_predictions(pdr_long)
    baseline_panels = baseline_panels_with_arrays.drop(columns=["y_true_array", "y_prob_array", "y_pred_array"])
    max_fn_by_panel = None
    if config.keep_fn_cap:
        max_fn_by_panel = {str(row["panel"]): int(row["fn"]) for _, row in baseline_panels.iterrows()}

    candidate_df = evaluate_panel_candidates(wide, source_cols, config, max_fn_by_panel)
    candidate_df = pd.concat(
        [candidate_df, reported_baseline_candidates(baseline_panels)],
        ignore_index=True,
        sort=False,
    )
    selected_panels = select_panel_best(candidate_df, baseline_panels, config)
    selected_pred, selected_panels_with_arrays = selected_predictions(wide, selected_panels, baseline_pred)
    selected_panels_out = selected_panels_with_arrays.drop(columns=["y_true_array", "y_prob_array", "y_pred_array"])

    baseline_summary = pd.DataFrame(summary_rows("pdr_selected_00_58_fn0", baseline_panels_with_arrays))
    selected_summary = pd.DataFrame(summary_rows("pdr_tree_blend_selected", selected_panels_with_arrays))
    comparison_summary = pd.concat([baseline_summary, selected_summary], ignore_index=True)

    wide.to_csv(run_dir / "pdr_tree_aligned_probabilities.csv", index=False)
    candidate_df.to_csv(run_dir / "pdr_tree_candidate_scores.csv", index=False)
    baseline_panels.to_csv(run_dir / "pdr_tree_baseline_panel_metrics.csv", index=False)
    selected_panels_out.to_csv(run_dir / "pdr_tree_selected_panel_blends.csv", index=False)
    selected_pred.to_csv(run_dir / "pdr_tree_selected_predictions.csv", index=False)
    baseline_pred.to_csv(run_dir / "pdr_tree_baseline_predictions.csv", index=False)
    comparison_summary.to_csv(run_dir / "pdr_tree_model_comparison_summary.csv", index=False)

    payload = {
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "pdr_oof_tree_blend_search",
        "pdr_root": str(Path(args.pdr_root)),
        "tree_runs": {name: str(path) for name, path in tree_runs.items()},
        "source_columns": source_cols,
        "excluded_pdr_models": sorted(DEFAULT_EXCLUDE_MODELS),
        "search_config": config.__dict__,
    }
    (run_dir / "model_params.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    write_notes(
        run_dir=run_dir,
        run_id=run_id,
        source_cols=source_cols,
        tree_runs=tree_runs,
        baseline_summary=baseline_summary,
        selected_summary=selected_summary,
        baseline_panels=baseline_panels,
        selected_panels=selected_panels_out,
        config=config,
    )

    print(run_dir)
    print(comparison_summary.to_string(index=False))
    print(selected_panels_out.sort_values("panel").to_string(index=False))


if __name__ == "__main__":
    main()
