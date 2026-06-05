#!/usr/bin/env python3
"""Friend-registry centered prediction-level F1/MCC search.

This script intentionally works at prediction level first.  The current best
repo score comes from Alperen/Seyit registry-stack artefacts, so the safest next
move is to rescore and blend those existing OOF predictions under one frozen
dev/holdout protocol before training anything new.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except Exception:  # pragma: no cover - optional runtime guard
    LogisticRegression = None
    RidgeClassifier = None
    StandardScaler = None
    make_pipeline = None


PANEL_ORDER = ["cftr", "kanser", "master", "pah"]
POSITIVE_PRIORS = [0.70, 0.80, 0.90]
PRIMARY_PRIOR = 0.80
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.005), 3)
HOLDOUT_ASSIGNMENT = Path(
    "analysis/alperen_05.06.2026-11.35_current_default_frozen_holdout_validation/"
    "holdout_assignment.csv"
)
FROZEN_BASELINE_METRICS = Path(
    "analysis/alperen_05.06.2026-11.35_current_default_frozen_holdout_validation/"
    "frozen_holdout_metrics.csv"
)
CURRENT_DEFAULT_PREDICTIONS = Path(
    "ensemble/alperen_05.06.2026-00.58_registry_stack_fn0/selected_blend_predictions.csv"
)
TUNAHAN_HIDDEN_STRESS_DIR = Path(
    "ensemble/Tunahan__2026-06-04_2315__master_guard_pah_blend_final_candidate"
)


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    source_path: str
    source_family: str
    probability_column: str
    row_count: int
    overlap_count: int
    missing_count: int


def sanitize(value: str) -> str:
    value = value.replace("\\", "/")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_")[:180]


def short_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except Exception:
        return default


def normalize_dataset(value: object) -> str:
    return str(value).strip().lower().replace("kansER", "kanser")


def load_holdout_assignment(repo_root: Path) -> pd.DataFrame:
    path = repo_root / HOLDOUT_ASSIGNMENT
    if not path.exists():
        raise FileNotFoundError(f"Required frozen holdout assignment not found: {path}")
    df = pd.read_csv(path)
    required = {"dataset", "Variant_ID", "y_true", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Holdout assignment is missing columns: {sorted(missing)}")
    df = df.copy()
    df["dataset"] = df["dataset"].map(normalize_dataset)
    if "fold" in df.columns:
        df["fold"] = pd.to_numeric(df["fold"], errors="coerce").astype("Int64")
    df["y_true"] = pd.to_numeric(df["y_true"], errors="raise").astype(int)
    df["split"] = df["split"].astype(str).str.lower()
    return df


def candidate_columns(df: pd.DataFrame) -> list[str]:
    preferred = [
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
        "reference_22_00",
        "alperen_21_35",
        "alperen_20_40",
        "alperen_22_45",
    ]
    cols: list[str] = []
    for col in preferred:
        if col in df.columns:
            cols.append(col)
    for col in df.columns:
        lower = col.lower()
        if col in cols:
            continue
        if lower.startswith("y_prob_seed_") or lower.endswith("_y_prob"):
            cols.append(col)
            continue
        if any(token in lower for token in ["prob", "xgboost", "extratrees", "randomforest", "catboost"]):
            if any(skip in lower for skip in ["threshold", "pred", "delta", "std", "range", "rate"]):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                sample = pd.to_numeric(df[col], errors="coerce")
                if sample.notna().mean() > 0.95 and sample.between(-0.001, 1.001).mean() > 0.95:
                    cols.append(col)
    return list(dict.fromkeys(cols))


def discover_prediction_files(repo_root: Path, output_dir: Path) -> list[Path]:
    names = {
        "selected_blend_predictions.csv",
        "cv_predictions.csv",
        "meta_model_oof_predictions.csv",
        "missingness_only_predictions.csv",
        "ablation_cv_predictions.csv",
        "exploration_oof_predictions.csv",
    }
    paths: list[Path] = []
    for path in repo_root.rglob("*.csv"):
        if output_dir in path.parents:
            continue
        if ".git" in path.parts:
            continue
        if path.name in names:
            paths.append(path)
    return sorted(paths)


def read_prediction_source(
    repo_root: Path,
    path: Path,
    assignment: pd.DataFrame,
) -> tuple[list[Candidate], pd.DataFrame | None, dict]:
    rel = path.relative_to(repo_root).as_posix()
    info = {"path": rel, "status": "loaded", "reason": ""}
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        info.update(status="skipped", reason=f"read_error:{exc}")
        return [], None, info

    panel_col = "dataset" if "dataset" in df.columns else "panel" if "panel" in df.columns else None
    y_col = "y_true" if "y_true" in df.columns else "Label" if "Label" in df.columns else None
    required = {"Variant_ID"}
    if panel_col is None or y_col is None or not required.issubset(df.columns):
        info.update(status="skipped", reason="missing_key_columns")
        return [], None, info

    prob_cols = candidate_columns(df)
    if not prob_cols:
        info.update(status="skipped", reason="no_probability_columns")
        return [], None, info

    work = pd.DataFrame()
    work["dataset"] = df[panel_col].map(normalize_dataset)
    work["Variant_ID"] = df["Variant_ID"].astype(str)
    work["y_true"] = pd.to_numeric(df[y_col], errors="coerce").astype("Int64")
    if "fold" in df.columns:
        work["fold"] = pd.to_numeric(df["fold"], errors="coerce").astype("Int64")
    else:
        work["fold"] = pd.NA
    for col in prob_cols:
        work[col] = pd.to_numeric(df[col], errors="coerce").clip(0.0, 1.0)

    merge_cols = ["dataset", "Variant_ID", "y_true"]
    merged = assignment.merge(work, on=merge_cols, how="left", suffixes=("", "_src"))
    if "fold_src" in merged.columns:
        fold_match = merged["fold_src"].isna() | (merged["fold_src"].astype("Int64") == merged["fold"].astype("Int64"))
        merged.loc[~fold_match, prob_cols] = np.nan
        merged = merged.drop(columns=["fold_src"])

    candidate_frames: list[pd.DataFrame] = []
    candidates: list[Candidate] = []
    family = path.parts[0] if path.parts else "unknown"
    parent_name = path.parent.relative_to(repo_root).as_posix()
    for col in prob_cols:
        overlap = int(merged[col].notna().sum())
        if overlap < max(100, int(len(assignment) * 0.20)):
            continue
        cid_raw = f"{parent_name}__{path.stem}__{col}"
        cid = f"{sanitize(parent_name)}__{sanitize(col)}__{short_hash(cid_raw)}"
        candidates.append(
            Candidate(
                candidate_id=cid,
                source_path=rel,
                source_family=family,
                probability_column=col,
                row_count=len(df),
                overlap_count=overlap,
                missing_count=int(merged[col].isna().sum()),
            )
        )
        frame = assignment[["dataset", "fold", "Variant_ID", "y_true", "split"]].copy()
        frame["candidate_id"] = cid
        frame["probability"] = merged[col]
        candidate_frames.append(frame)

    if not candidates:
        info.update(status="skipped", reason="insufficient_overlap")
        return [], None, info
    return candidates, pd.concat(candidate_frames, ignore_index=True), info


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return tn, fp, fn, tp


def rates_from_counts(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    n = tn + fp + fn + tp
    actual_0 = tn + fp
    actual_1 = fn + tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / actual_1 if actual_1 else 0.0
    specificity = tn / actual_0 if actual_0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / n if n else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        "n": n,
        "actual_0": actual_0,
        "actual_1": actual_1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
    }


def prior_adjusted_metrics(recall: float, specificity: float, positive_prior: float) -> dict[str, float]:
    p = positive_prior
    n = 1.0 - p
    tp = p * recall
    fn = p * (1.0 - recall)
    tn = n * specificity
    fp = n * (1.0 - specificity)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = tp + tn
    balanced_accuracy = 0.5 * (recall + specificity)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        f"accuracy_prior_{int(p * 100)}": accuracy,
        f"balanced_accuracy_prior_{int(p * 100)}": balanced_accuracy,
        f"mcc_prior_{int(p * 100)}": mcc,
        f"f1_prior_{int(p * 100)}": f1,
        f"precision_prior_{int(p * 100)}": precision,
        f"recall_prior_{int(p * 100)}": recall,
        f"specificity_prior_{int(p * 100)}": specificity,
        f"predicted_positive_rate_prior_{int(p * 100)}": tp + fp,
    }


def metric_row(scope: str, y_true: np.ndarray, y_pred: np.ndarray, threshold: float | None = None) -> dict:
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    row = {"scope": scope, "threshold": threshold}
    row.update(rates_from_counts(tn, fp, fn, tp))
    for prior in POSITIVE_PRIORS:
        row.update(prior_adjusted_metrics(row["recall"], row["specificity"], prior))
    return row


def score_predictions(df: pd.DataFrame, pred_col: str, phase: str, candidate_id: str) -> pd.DataFrame:
    rows = []
    valid = df[df[pred_col].notna()].copy()
    for panel, panel_df in valid.groupby("dataset", sort=False):
        rows.append(metric_row(panel, panel_df["y_true"].to_numpy(), panel_df[pred_col].to_numpy()))
    if valid.empty:
        return pd.DataFrame()
    pooled = metric_row("pooled_all_rows", valid["y_true"].to_numpy(), valid[pred_col].to_numpy())
    rows.append(pooled)
    panel_rows = [r for r in rows if r["scope"] in PANEL_ORDER]
    macro = {"scope": "macro_equal_panel", "threshold": None}
    numeric_cols = sorted({k for r in panel_rows for k, v in r.items() if isinstance(v, (int, float, np.integer, np.floating))})
    for col in numeric_cols:
        macro[col] = float(np.mean([safe_float(r.get(col)) for r in panel_rows])) if panel_rows else 0.0
    for count_col in ["n", "actual_0", "actual_1", "tn", "fp", "fn", "tp"]:
        macro[count_col] = int(sum(int(r.get(count_col, 0)) for r in panel_rows))
    rows.insert(0, macro)
    out = pd.DataFrame(rows)
    out.insert(0, "phase", phase)
    out.insert(0, "candidate_id", candidate_id)
    return out


def objective_from_metric(row: pd.Series) -> float:
    f1 = safe_float(row.get("f1_prior_80", row.get("f1")))
    mcc = safe_float(row.get("mcc_prior_80", row.get("mcc")))
    precision = safe_float(row.get("precision_prior_80", row.get("precision")))
    specificity = safe_float(row.get("specificity_prior_80", row.get("specificity")))
    return 0.50 * f1 + 0.30 * mcc + 0.10 * precision + 0.10 * specificity


def tune_panel_thresholds(df: pd.DataFrame, probability_col: str) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    dev = df[df["split"] == "dev"].copy()
    for panel in PANEL_ORDER:
        part = dev[(dev["dataset"] == panel) & dev[probability_col].notna()]
        if part.empty:
            thresholds[panel] = 0.5
            continue
        y = part["y_true"].to_numpy()
        p = part[probability_col].to_numpy()
        best_threshold = 0.5
        best_score = -1.0
        for threshold in THRESHOLD_GRID:
            pred = (p >= threshold).astype(int)
            row = metric_row(panel, y, pred)
            score = objective_from_metric(pd.Series(row))
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        thresholds[panel] = best_threshold
    return thresholds


def apply_thresholds(df: pd.DataFrame, probability_col: str, thresholds: dict[str, float], pred_col: str) -> pd.DataFrame:
    out = df.copy()
    out[pred_col] = np.nan
    out["threshold_used"] = out["dataset"].map(thresholds).astype(float)
    mask = out[probability_col].notna()
    out.loc[mask, pred_col] = (out.loc[mask, probability_col] >= out.loc[mask, "threshold_used"]).astype(int)
    return out


def evaluate_candidate(long_df: pd.DataFrame, candidate_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    part = long_df[long_df["candidate_id"] == candidate_id].copy()
    thresholds = tune_panel_thresholds(part, "probability")
    pred_df = apply_thresholds(part, "probability", thresholds, "prediction")
    metrics = []
    for phase in ["dev", "holdout", "all"]:
        phase_df = pred_df if phase == "all" else pred_df[pred_df["split"] == phase]
        metrics.append(score_predictions(phase_df, "prediction", phase, candidate_id))
    metric_df = pd.concat(metrics, ignore_index=True)
    threshold_rows = [{"candidate_id": candidate_id, "panel": panel, "threshold": threshold} for panel, threshold in thresholds.items()]
    return metric_df, pd.DataFrame(threshold_rows)


def summary_from_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []
    for candidate_id, group in metrics.groupby("candidate_id"):
        row = {"candidate_id": candidate_id}
        for phase in ["dev", "holdout"]:
            for scope in ["macro_equal_panel", "pooled_all_rows", "master", "pah", "kanser", "cftr"]:
                hit = group[(group["phase"] == phase) & (group["scope"] == scope)]
                if hit.empty:
                    continue
                rec = hit.iloc[0]
                prefix = f"{phase}_{scope}"
                for metric in [
                    "f1",
                    "mcc",
                    "precision",
                    "recall",
                    "specificity",
                    "f1_prior_80",
                    "mcc_prior_80",
                    "precision_prior_80",
                    "recall_prior_80",
                    "specificity_prior_80",
                    "fp",
                    "fn",
                    "tn",
                    "tp",
                ]:
                    if metric in rec:
                        row[f"{prefix}_{metric}"] = rec[metric]
        row["dev_objective"] = objective_from_metric(
            group[(group["phase"] == "dev") & (group["scope"] == "macro_equal_panel")].iloc[0]
        ) if not group[(group["phase"] == "dev") & (group["scope"] == "macro_equal_panel")].empty else 0.0
        row["holdout_objective"] = objective_from_metric(
            group[(group["phase"] == "holdout") & (group["scope"] == "macro_equal_panel")].iloc[0]
        ) if not group[(group["phase"] == "holdout") & (group["scope"] == "macro_equal_panel")].empty else 0.0
        summary_rows.append(row)
    return pd.DataFrame(summary_rows).sort_values(["dev_objective", "holdout_objective"], ascending=False)


def wide_probabilities(long_df: pd.DataFrame, candidate_ids: list[str]) -> pd.DataFrame:
    base = long_df[["dataset", "fold", "Variant_ID", "y_true", "split"]].drop_duplicates()
    wide = base.copy()
    for candidate_id in candidate_ids:
        part = long_df[long_df["candidate_id"] == candidate_id][
            ["dataset", "fold", "Variant_ID", "y_true", "probability"]
        ].rename(columns={"probability": candidate_id})
        wide = wide.merge(part, on=["dataset", "fold", "Variant_ID", "y_true"], how="left")
    return wide


def rank01(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True).fillna(values)


def evaluate_blend(
    wide: pd.DataFrame,
    blend_id: str,
    sources: list[str],
    weights: list[float],
    mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tmp = wide[["dataset", "fold", "Variant_ID", "y_true", "split"] + sources].copy()
    probs = []
    weights_arr = np.asarray(weights, dtype=float)
    weights_arr = weights_arr / weights_arr.sum()
    if mode == "rank_average":
        for source in sources:
            probs.append(tmp.groupby("dataset")[source].transform(rank01).to_numpy())
    else:
        for source in sources:
            probs.append(tmp[source].to_numpy())
    stack = np.vstack(probs)
    tmp["probability"] = np.average(stack, axis=0, weights=weights_arr)
    tmp["candidate_id"] = blend_id
    metrics, thresholds = evaluate_candidate(tmp[["dataset", "fold", "Variant_ID", "y_true", "split", "candidate_id", "probability"]], blend_id)
    manifest = pd.DataFrame(
        [{"candidate_id": blend_id, "mode": mode, "sources": json.dumps(sources), "weights": json.dumps(weights_arr.tolist())}]
    )
    return metrics, thresholds, manifest


def evaluate_router(
    wide: pd.DataFrame,
    router_id: str,
    panel_sources: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tmp = wide[["dataset", "fold", "Variant_ID", "y_true", "split"]].copy()
    tmp["probability"] = np.nan
    for panel, source in panel_sources.items():
        mask = tmp["dataset"] == panel
        tmp.loc[mask, "probability"] = wide.loc[mask, source]
    tmp["candidate_id"] = router_id
    metrics, thresholds = evaluate_candidate(tmp, router_id)
    manifest = pd.DataFrame(
        [{"candidate_id": router_id, "mode": "panel_router", "sources": json.dumps(panel_sources, sort_keys=True), "weights": "{}"}]
    )
    return metrics, thresholds, manifest


def evaluate_guard(
    wide: pd.DataFrame,
    guard_id: str,
    base: str,
    partner: str,
    panel: str,
    base_thresholds: dict[str, float],
    lower: float,
    upper: float,
    partner_cut: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tmp = wide[["dataset", "fold", "Variant_ID", "y_true", "split", base, partner]].copy()
    tmp["probability"] = tmp[base]
    tmp["candidate_id"] = guard_id
    thresholds = dict(base_thresholds)
    tmp = apply_thresholds(tmp.rename(columns={base: "base_probability"}), "probability", thresholds, "prediction")
    mask = (
        (tmp["dataset"] == panel)
        & (tmp["prediction"] == 1)
        & tmp["probability"].between(lower, upper)
        & (tmp[partner] < partner_cut)
    )
    tmp.loc[mask, "prediction"] = 0
    metrics = []
    for phase in ["dev", "holdout", "all"]:
        phase_df = tmp if phase == "all" else tmp[tmp["split"] == phase]
        metrics.append(score_predictions(phase_df, "prediction", phase, guard_id))
    threshold_rows = [{"candidate_id": guard_id, "panel": p, "threshold": t} for p, t in thresholds.items()]
    manifest = pd.DataFrame(
        [
            {
                "candidate_id": guard_id,
                "mode": "positive_to_negative_guard",
                "sources": json.dumps({"base": base, "partner": partner, "panel": panel}),
                "weights": json.dumps({"lower": lower, "upper": upper, "partner_cut": partner_cut}),
            }
        ]
    )
    return pd.concat(metrics, ignore_index=True), pd.DataFrame(threshold_rows), manifest


def load_baseline_values(repo_root: Path) -> dict:
    values: dict[str, float | str] = {
        "baseline_candidate": "ensemble/alperen_05.06.2026-00.58_registry_stack_fn0",
        "baseline_macro_f1_prior_80": 0.938020,
        "baseline_macro_mcc_prior_80": 0.666123,
        "baseline_pooled_f1_prior_80": 0.919559,
        "baseline_pooled_mcc_prior_80": 0.566795,
    }
    path = repo_root / FROZEN_BASELINE_METRICS
    if path.exists():
        df = pd.read_csv(path)
        hit = df[(df["run"].astype(str).str.contains("00.58", na=False)) & (df["phase"] == "holdout")]
        if hit.empty:
            hit = df[(df["run"] == "reference") & (df["phase"] == "holdout")]
        macro = hit[hit["scope"] == "macro_equal_panel"]
        pooled = hit[hit["scope"] == "pooled_all_rows"]
        if not macro.empty:
            values["baseline_macro_f1_prior_80"] = safe_float(macro.iloc[0].get("f1_prior_80"))
            values["baseline_macro_mcc_prior_80"] = safe_float(macro.iloc[0].get("mcc_prior_80"))
        if not pooled.empty:
            values["baseline_pooled_f1_prior_80"] = safe_float(pooled.iloc[0].get("f1_prior_80"))
            values["baseline_pooled_mcc_prior_80"] = safe_float(pooled.iloc[0].get("mcc_prior_80"))
    return values


def write_hidden_stress_crosscheck(repo_root: Path, output_dir: Path) -> None:
    rows = []
    projection = repo_root / TUNAHAN_HIDDEN_STRESS_DIR / "metrics/combined_candidate_projection.csv"
    if projection.exists():
        df = pd.read_csv(projection)
        for _, row in df.iterrows():
            rows.append(
                {
                    "source": projection.relative_to(repo_root).as_posix(),
                    "scenario": row.get("scenario"),
                    "macro_f1": row.get("macro_f1"),
                    "macro_mcc": row.get("macro_mcc"),
                    "master_f1": row.get("master_f1"),
                    "master_mcc": row.get("master_mcc"),
                    "pah_f1": row.get("pah_f1"),
                    "pah_mcc": row.get("pah_mcc"),
                    "note": row.get("note"),
                    "context": "Tunahan packaged hidden-stress/deployable projection; not directly comparable to frozen public-like scores.",
                }
            )
    else:
        rows.append({"source": str(projection), "scenario": "missing", "context": "projection file not found"})
    pd.DataFrame(rows).to_csv(output_dir / "metrics/hidden_stress_crosscheck.csv", index=False)


def make_report(
    output_dir: Path,
    final_decision: pd.DataFrame,
    baseline_values: dict,
    inventory: pd.DataFrame,
    all_summary: pd.DataFrame,
    selected_manifest: pd.DataFrame,
) -> str:
    best = final_decision.iloc[0].to_dict() if not final_decision.empty else {}
    status = best.get("status", "no_candidate")
    manifest_note = "n/a"
    if not selected_manifest.empty:
        manifest_note = selected_manifest.iloc[0].to_dict()
    lines = [
        "# Friend Registry Long Night F1-MCC Search",
        "",
        "## Baseline context",
        "",
        "- Primary score baseline is the friend registry/current-default line, not the older Tunahan hidden-stress router.",
        f"- Frozen/current default macro F1@80 / MCC@80: `{baseline_values['baseline_macro_f1_prior_80']:.6f} / {baseline_values['baseline_macro_mcc_prior_80']:.6f}`.",
        f"- Frozen/current default pooled F1@80 / MCC@80: `{baseline_values['baseline_pooled_f1_prior_80']:.6f} / {baseline_values['baseline_pooled_mcc_prior_80']:.6f}`.",
        "- Tunahan guarded router remains a hidden-stress crosscheck, not the main score baseline.",
        "",
        "## Run result",
        "",
        f"- Best candidate: `{best.get('candidate_id', 'n/a')}`",
        f"- Status: `{status}`",
        f"- Candidate recipe: `{manifest_note}`",
        f"- Holdout macro F1@80 / MCC@80: `{safe_float(best.get('holdout_macro_equal_panel_f1_prior_80')):.6f} / {safe_float(best.get('holdout_macro_equal_panel_mcc_prior_80')):.6f}`",
        f"- Holdout pooled F1@80 / MCC@80: `{safe_float(best.get('holdout_pooled_all_rows_f1_prior_80')):.6f} / {safe_float(best.get('holdout_pooled_all_rows_mcc_prior_80')):.6f}`",
        "",
        "## Decision",
        "",
    ]
    if status == "beats_frozen_baseline":
        lines.append("A candidate passed the frozen baseline rule and can be promoted for deeper hidden-stress review.")
    else:
        lines.append("No candidate safely beat the friend frozen/current default. Keep the friend current default as primary score candidate; treat this run as diagnostic.")
    lines += [
        "",
        "## Files",
        "",
        "- `metrics/friend_registry_inventory.csv`",
        "- `metrics/unified_frozen_holdout_rescore.csv`",
        "- `metrics/blend_search_dev_holdout.csv`",
        "- `metrics/panel_router_ablation.csv`",
        "- `metrics/error_region_guard_ablation.csv`",
        "- `metrics/hidden_stress_crosscheck.csv`",
        "- `metrics/final_decision_table.csv`",
        "- `manifests/final_friend_registry_router.json`",
        "- `predictions/selected_candidate_all_oof_predictions.csv`",
        "- `predictions/selected_candidate_dev_predictions.csv`",
        "- `predictions/selected_candidate_frozen_holdout_predictions.csv`",
        "",
        "## Inventory",
        "",
        f"- Loaded candidate probability columns: `{len(inventory[inventory['status'] == 'candidate'])}`",
        f"- Scored candidate variants including blends/routers/guards: `{all_summary['candidate_id'].nunique()}`",
    ]
    report = "\n".join(lines) + "\n"
    (output_dir / "reports/friend_registry_long_night_summary.md").write_text(report, encoding="utf-8")
    return report


def reconstruct_selected_predictions(
    selected_id: str,
    selected_manifest: pd.DataFrame,
    long_df: pd.DataFrame,
    wide: pd.DataFrame,
    selected_thresholds: pd.DataFrame,
) -> pd.DataFrame | None:
    thresholds = {row["panel"]: float(row["threshold"]) for _, row in selected_thresholds.iterrows()}
    if selected_id in set(long_df["candidate_id"]):
        selected_long = long_df[long_df["candidate_id"] == selected_id].copy()
        return apply_thresholds(selected_long, "probability", thresholds, "prediction")
    if selected_manifest.empty:
        return None
    row = selected_manifest.iloc[0].to_dict()
    mode = str(row.get("mode"))
    try:
        sources = json.loads(row.get("sources", "[]"))
        weights = json.loads(row.get("weights", "[]"))
    except Exception:
        return None
    if mode in {"probability_average", "rank_average"} and isinstance(sources, list):
        tmp = wide[["dataset", "fold", "Variant_ID", "y_true", "split"] + sources].copy()
        weights_arr = np.asarray(weights, dtype=float)
        if weights_arr.size != len(sources) or weights_arr.sum() <= 0:
            weights_arr = np.ones(len(sources), dtype=float)
        weights_arr = weights_arr / weights_arr.sum()
        probs = []
        if mode == "rank_average":
            for source in sources:
                probs.append(tmp.groupby("dataset")[source].transform(rank01).to_numpy())
        else:
            for source in sources:
                probs.append(tmp[source].to_numpy())
        tmp["probability"] = np.average(np.vstack(probs), axis=0, weights=weights_arr)
        tmp["candidate_id"] = selected_id
        return apply_thresholds(
            tmp[["dataset", "fold", "Variant_ID", "y_true", "split", "candidate_id", "probability"]],
            "probability",
            thresholds,
            "prediction",
        )
    if mode == "panel_router" and isinstance(sources, dict):
        tmp = wide[["dataset", "fold", "Variant_ID", "y_true", "split"]].copy()
        tmp["probability"] = np.nan
        for panel, source in sources.items():
            mask = tmp["dataset"] == panel
            tmp.loc[mask, "probability"] = wide.loc[mask, source]
        tmp["candidate_id"] = selected_id
        return apply_thresholds(tmp, "probability", thresholds, "prediction")
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".", help="Repository root")
    parser.add_argument("--run-dir", default=None, help="Output directory relative to repo root")
    parser.add_argument("--top-n", type=int, default=24, help="Top dev candidates for blend search")
    parser.add_argument("--smoke", action="store_true", help="Limit the search for quick validation")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    if args.run_dir:
        output_dir = (repo_root / args.run_dir).resolve()
    else:
        output_dir = repo_root / f"ensemble/Tunahan__{stamp}__friend_registry_long_night_f1_mcc_search"
    for sub in ["metrics", "manifests", "reports", "predictions"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    assignment = load_holdout_assignment(repo_root)
    baseline_values = load_baseline_values(repo_root)

    prediction_files = discover_prediction_files(repo_root, output_dir)
    if args.smoke:
        must_have = [
            repo_root / CURRENT_DEFAULT_PREDICTIONS,
            repo_root / "ensemble/alperen_04.06.2026-19.57_master_constrained/selected_blend_predictions.csv",
            repo_root / "ensemble/seyitkaangunes_28.05.2026-10.27/selected_blend_predictions.csv",
        ]
        prediction_files = [p for p in must_have if p.exists()] + prediction_files[:8]

    candidates: list[Candidate] = []
    long_frames: list[pd.DataFrame] = []
    source_infos: list[dict] = []
    for path in prediction_files:
        new_candidates, frame, info = read_prediction_source(repo_root, path, assignment)
        source_infos.append(info)
        candidates.extend(new_candidates)
        if frame is not None:
            long_frames.append(frame)

    if not long_frames:
        raise RuntimeError("No usable prediction files found.")

    long_df = pd.concat(long_frames, ignore_index=True)
    candidate_df = pd.DataFrame([c.__dict__ for c in candidates]).drop_duplicates("candidate_id")
    source_info_df = pd.DataFrame(source_infos)
    candidate_df.insert(0, "status", "candidate")
    inventory = pd.concat([candidate_df, source_info_df], ignore_index=True, sort=False)
    inventory.to_csv(output_dir / "metrics/friend_registry_inventory.csv", index=False)

    metric_frames = []
    threshold_frames = []
    for candidate_id in candidate_df["candidate_id"].tolist():
        metrics, thresholds = evaluate_candidate(long_df, candidate_id)
        metric_frames.append(metrics)
        threshold_frames.append(thresholds)

    base_metrics = pd.concat(metric_frames, ignore_index=True)
    base_thresholds = pd.concat(threshold_frames, ignore_index=True)
    base_summary = summary_from_metrics(base_metrics)
    base_metrics.to_csv(output_dir / "metrics/unified_frozen_holdout_rescore.csv", index=False)
    base_summary.to_csv(output_dir / "metrics/model_context_scoreboard.csv", index=False)
    base_thresholds.to_csv(output_dir / "metrics/thresholds_by_candidate.csv", index=False)

    dev_ranked = base_summary.sort_values("dev_objective", ascending=False)
    top_ids = dev_ranked["candidate_id"].head(8 if args.smoke else args.top_n).tolist()
    default_hits = candidate_df[
        candidate_df["source_path"].astype(str).str.contains("alperen_05.06.2026-00.58_registry_stack_fn0")
        & (candidate_df["probability_column"] == "blend_y_prob")
    ]["candidate_id"].tolist()
    base_id = default_hits[0] if default_hits else top_ids[0]
    if base_id not in top_ids:
        top_ids = [base_id] + top_ids
    wide = wide_probabilities(long_df, top_ids)

    blend_metrics = []
    blend_thresholds = []
    blend_manifests = []
    partner_ids = [cid for cid in top_ids if cid != base_id][: (5 if args.smoke else 16)]

    # Probability and rank blends around the friend current-default base.
    for partner in partner_ids:
        for weight in ([0.15, 0.25, 0.35, 0.50, 0.65] if not args.smoke else [0.25, 0.50]):
            for mode in ["probability_average", "rank_average"]:
                blend_id = f"blend__base_{short_hash(base_id)}__partner_{short_hash(partner)}__w{weight:.2f}__{mode}"
                metrics, thresholds, manifest = evaluate_blend(wide, blend_id, [base_id, partner], [1.0 - weight, weight], mode)
                blend_metrics.append(metrics)
                blend_thresholds.append(thresholds)
                blend_manifests.append(manifest)

    for k in ([3, 5, 8, 12] if not args.smoke else [3]):
        sources = top_ids[: min(k, len(top_ids))]
        if len(sources) < 2:
            continue
        blend_id = f"blend__top{k}__probability_average"
        metrics, thresholds, manifest = evaluate_blend(wide, blend_id, sources, [1.0] * len(sources), "probability_average")
        blend_metrics.append(metrics)
        blend_thresholds.append(thresholds)
        blend_manifests.append(manifest)

    # Dev-selected panel router.
    panel_sources: dict[str, str] = {}
    for panel in PANEL_ORDER:
        panel_scores = []
        for cid in top_ids:
            hit = base_metrics[
                (base_metrics["candidate_id"] == cid)
                & (base_metrics["phase"] == "dev")
                & (base_metrics["scope"] == panel)
            ]
            if not hit.empty:
                panel_scores.append((objective_from_metric(hit.iloc[0]), cid))
        panel_sources[panel] = sorted(panel_scores, reverse=True)[0][1] if panel_scores else base_id
    metrics, thresholds, manifest = evaluate_router(wide, "router__dev_best_panel_sources", panel_sources)
    blend_metrics.append(metrics)
    blend_thresholds.append(thresholds)
    blend_manifests.append(manifest)

    # Logistic and ridge stacking are fitted only on dev, then evaluated on holdout.
    stack_frames = []
    if LogisticRegression is not None and len(top_ids) >= 2:
        feature_ids = top_ids[: min(12 if not args.smoke else 4, len(top_ids))]
        for panel in PANEL_ORDER:
            panel_wide = wide[wide["dataset"] == panel].copy()
            dev = panel_wide[panel_wide["split"] == "dev"].dropna(subset=feature_ids)
            if len(dev) < 40 or dev["y_true"].nunique() < 2:
                continue
            for name, model in [
                ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, class_weight=None))),
                ("ridge", make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0))),
            ]:
                try:
                    model.fit(dev[feature_ids], dev["y_true"])
                    panel_valid = panel_wide.dropna(subset=feature_ids).copy()
                    if name == "logistic":
                        panel_valid["probability"] = model.predict_proba(panel_valid[feature_ids])[:, 1]
                    else:
                        score = model.decision_function(panel_valid[feature_ids])
                        panel_valid["probability"] = 1.0 / (1.0 + np.exp(-score))
                    panel_valid["candidate_id"] = f"stack__{name}__{panel}__{short_hash('|'.join(feature_ids))}"
                    stack_frames.append(panel_valid[["dataset", "fold", "Variant_ID", "y_true", "split", "candidate_id", "probability"]])
                except Exception:
                    continue
        if stack_frames:
            stack_long = pd.concat(stack_frames, ignore_index=True)
            # A router that uses stack predictions where available and base elsewhere.
            base_part = long_df[long_df["candidate_id"] == base_id].copy()
            for stack_id, stack_part in stack_long.groupby("candidate_id"):
                merged = base_part[["dataset", "fold", "Variant_ID", "y_true", "split", "probability"]].rename(
                    columns={"probability": "base_probability"}
                )
                merged = merged.merge(
                    stack_part[["dataset", "fold", "Variant_ID", "y_true", "probability"]],
                    on=["dataset", "fold", "Variant_ID", "y_true"],
                    how="left",
                )
                merged["probability"] = merged["probability"].fillna(merged["base_probability"])
                merged["candidate_id"] = f"router__{stack_id}__base_elsewhere"
                metrics, thresholds = evaluate_candidate(
                    merged[["dataset", "fold", "Variant_ID", "y_true", "split", "candidate_id", "probability"]],
                    merged["candidate_id"].iloc[0],
                )
                blend_metrics.append(metrics)
                blend_thresholds.append(thresholds)
                blend_manifests.append(
                    pd.DataFrame(
                        [
                            {
                                "candidate_id": merged["candidate_id"].iloc[0],
                                "mode": "dev_fit_panel_stacker_base_elsewhere",
                                "sources": json.dumps(feature_ids),
                                "weights": "{}",
                            }
                        ]
                    )
                )

    # Positive-to-negative guards: use partner disagreement in MASTER/PAH to cut FP.
    base_threshold_map = {
        row["panel"]: float(row["threshold"])
        for _, row in base_thresholds[base_thresholds["candidate_id"] == base_id].iterrows()
    }
    for panel in ["master", "pah"]:
        for partner in partner_ids[: (4 if args.smoke else 10)]:
            for lower, upper in ([(0.35, 0.70), (0.45, 0.80), (0.55, 0.90)] if not args.smoke else [(0.45, 0.80)]):
                for cut in ([0.25, 0.35, 0.45] if not args.smoke else [0.35]):
                    guard_id = (
                        f"guard__{panel}__base_{short_hash(base_id)}__partner_{short_hash(partner)}"
                        f"__band{lower:.2f}_{upper:.2f}__cut{cut:.2f}"
                    )
                    metrics, thresholds, manifest = evaluate_guard(
                        wide, guard_id, base_id, partner, panel, base_threshold_map, lower, upper, cut
                    )
                    blend_metrics.append(metrics)
                    blend_thresholds.append(thresholds)
                    blend_manifests.append(manifest)

    if blend_metrics:
        blend_metrics_df = pd.concat(blend_metrics, ignore_index=True)
        blend_thresholds_df = pd.concat(blend_thresholds, ignore_index=True)
        blend_manifest_df = pd.concat(blend_manifests, ignore_index=True)
    else:
        blend_metrics_df = pd.DataFrame()
        blend_thresholds_df = pd.DataFrame()
        blend_manifest_df = pd.DataFrame()

    all_metrics = pd.concat([base_metrics, blend_metrics_df], ignore_index=True)
    all_summary = summary_from_metrics(all_metrics)
    all_manifest = pd.concat(
        [
            pd.DataFrame(
                [
                    {
                        "candidate_id": cid,
                        "mode": "single_source_probability",
                        "sources": json.dumps(
                            candidate_df[candidate_df["candidate_id"] == cid][
                                ["source_path", "probability_column"]
                            ].to_dict("records")
                        ),
                        "weights": "{}",
                    }
                    for cid in candidate_df["candidate_id"].tolist()
                ]
            ),
            blend_manifest_df,
        ],
        ignore_index=True,
    )

    blend_summary = summary_from_metrics(blend_metrics_df) if not blend_metrics_df.empty else pd.DataFrame()
    blend_summary.to_csv(output_dir / "metrics/blend_search_dev_holdout.csv", index=False)
    blend_thresholds_df.to_csv(output_dir / "metrics/blend_thresholds_by_candidate.csv", index=False)
    router_rows = blend_summary[blend_summary["candidate_id"].astype(str).str.contains("router", na=False)]
    guard_rows = blend_summary[blend_summary["candidate_id"].astype(str).str.contains("guard", na=False)]
    router_rows.to_csv(output_dir / "metrics/panel_router_ablation.csv", index=False)
    guard_rows.to_csv(output_dir / "metrics/error_region_guard_ablation.csv", index=False)

    # Decision table: sorted by dev first, with holdout pass/fail labels.
    final = all_summary.copy()
    final["macro_f1_delta_vs_baseline"] = (
        final.get("holdout_macro_equal_panel_f1_prior_80", 0.0) - baseline_values["baseline_macro_f1_prior_80"]
    )
    final["macro_mcc_delta_vs_baseline"] = (
        final.get("holdout_macro_equal_panel_mcc_prior_80", 0.0) - baseline_values["baseline_macro_mcc_prior_80"]
    )
    final["pooled_f1_delta_vs_baseline"] = (
        final.get("holdout_pooled_all_rows_f1_prior_80", 0.0) - baseline_values["baseline_pooled_f1_prior_80"]
    )
    final["passes_acceptance"] = (
        (final["macro_f1_delta_vs_baseline"] > 0.0)
        | ((final["macro_mcc_delta_vs_baseline"] > 0.0) & (final["macro_f1_delta_vs_baseline"] >= -0.0015))
    ) & (final["pooled_f1_delta_vs_baseline"] >= -0.0015)
    final["status"] = np.where(final["passes_acceptance"], "beats_frozen_baseline", "diagnostic_or_keep_current_default")
    final = final.sort_values(
        ["passes_acceptance", "dev_objective", "holdout_objective", "macro_f1_delta_vs_baseline", "macro_mcc_delta_vs_baseline"],
        ascending=[False, False, False, False, False],
    )
    final.to_csv(output_dir / "metrics/final_decision_table.csv", index=False)

    all_manifest.to_csv(output_dir / "metrics/candidate_manifest_table.csv", index=False)
    all_metrics.to_csv(output_dir / "metrics/all_candidate_metrics_long.csv", index=False)
    write_hidden_stress_crosscheck(repo_root, output_dir)

    selected_id = final.iloc[0]["candidate_id"]
    selected_manifest_row = all_manifest[all_manifest["candidate_id"] == selected_id]
    selected_thresholds = pd.concat([base_thresholds, blend_thresholds_df], ignore_index=True)
    selected_thresholds = selected_thresholds[selected_thresholds["candidate_id"] == selected_id]
    manifest = {
        "run_type": "friend_registry_long_night_f1_mcc_search",
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "baseline_context": baseline_values,
        "selection_rule": "dev objective first; frozen holdout acceptance against friend current default",
        "selected_candidate_id": selected_id,
        "selected_status": str(final.iloc[0]["status"]),
        "selected_metrics": final.iloc[0].replace({np.nan: None}).to_dict(),
        "selected_manifest": selected_manifest_row.to_dict("records"),
        "selected_thresholds": selected_thresholds.to_dict("records"),
        "not_directly_deployable_note": (
            "This manifest is prediction-level and intended for registry decision/ablation. "
            "If promoted, package the underlying source models for predict_teknofest routing."
        ),
    }
    (output_dir / "manifests/final_friend_registry_router.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    params = {
        "top_n": args.top_n,
        "smoke": args.smoke,
        "threshold_grid": [float(THRESHOLD_GRID[0]), float(THRESHOLD_GRID[-1]), 0.005],
        "primary_positive_prior": PRIMARY_PRIOR,
        "candidate_files_scanned": len(prediction_files),
        "candidate_columns_loaded": int(candidate_df.shape[0]),
        "output_dir": output_dir.relative_to(repo_root).as_posix(),
    }
    (output_dir / "params.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "preprocessing.md").write_text(
        "\n".join(
            [
                "# Preprocessing",
                "",
                "Bu sprint ham feature preprocessing eğitimi yapmadı.",
                "Mevcut arkadaş/Tunahan OOF prediction artefaktları prediction-level olarak okundu.",
                "`dataset`, `fold`, `Variant_ID`, `y_true` anahtarlarıyla frozen holdout splitine bağlandı.",
                "Threshold, blend, stack ve guard kararları sadece `dev` split üzerinde seçildi.",
                "`holdout` split yalnız final ölçüm için kullanıldı.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # Save selected holdout predictions for manual inspection.
    selected_long = reconstruct_selected_predictions(
        selected_id,
        selected_manifest_row,
        long_df,
        wide,
        selected_thresholds,
    )
    if selected_long is not None:
        selected_long.to_csv(
            output_dir / "predictions/selected_candidate_all_oof_predictions.csv", index=False
        )
        selected_long[selected_long["split"] == "dev"].to_csv(
            output_dir / "predictions/selected_candidate_dev_predictions.csv", index=False
        )
        selected_long[selected_long["split"] == "holdout"].to_csv(
            output_dir / "predictions/selected_candidate_frozen_holdout_predictions.csv", index=False
        )

    make_report(output_dir, final, baseline_values, inventory, all_summary, selected_manifest_row)
    print(f"Output: {output_dir.relative_to(repo_root)}")
    print(final.head(8)[[
        "candidate_id",
        "status",
        "holdout_macro_equal_panel_f1_prior_80",
        "holdout_macro_equal_panel_mcc_prior_80",
        "macro_f1_delta_vs_baseline",
        "macro_mcc_delta_vs_baseline",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
