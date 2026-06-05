#!/usr/bin/env python3
"""Error-signature audit for the current MASTER/PAH router members.

This script does not train a new model. It turns the current best router's
MASTER and PAH mistakes into concrete feature/guard experiment ideas.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "master_pah_error_signature_analysis"
DATA_DIR = ROOT / "EĞİTİM (TRAIN) SETLERİ"
PREDICTION_POOL = ROOT / "outputs" / "master_pah_mcc_beast_run" / "predictions" / "combined_validation_prediction_pool.csv"
ROUTER_BEST = (
    ROOT
    / "outputs"
    / "panel_router_score_optimizer_with_exports"
    / "metrics"
    / "deployable_panel_router_best_table.csv"
)
PANELS = ("MASTER", "PAH")
PANEL_SPLITS = {"MASTER": "official_like_master", "PAH": "panel_no_overlap"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MASTER/PAH error signature audit.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prediction-pool", type=Path, default=PREDICTION_POOL)
    parser.add_argument("--router-best", type=Path, default=ROUTER_BEST)
    parser.add_argument("--top-n", type=int, default=80)
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "metrics": output_dir / "metrics",
        "reports": output_dir / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def safe_specificity(y_true: np.ndarray, pred: np.ndarray) -> float:
    neg = y_true == 0
    if not neg.any():
        return 0.0
    return float((pred[neg] == 0).mean())


def metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (score >= threshold).astype(int)
    y = y_true.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "threshold": float(threshold),
        "rows": int(len(y)),
        "label_0": int((y == 0).sum()),
        "label_1": int((y == 1).sum()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": safe_specificity(y, pred),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "predicted_positive_rate": float(pred.mean()) if len(pred) else 0.0,
    }


def load_router_members(path: Path) -> dict[str, dict[str, Any]]:
    table = pd.read_csv(path)
    out: dict[str, dict[str, Any]] = {}
    for panel in PANELS:
        row = table[table["dataset"].astype(str).str.upper() == panel].iloc[0]
        out[panel] = {
            "candidate": str(row["candidate"]),
            "model_id": str(row["model_id"]),
            "threshold": float(row["threshold"]),
            "split_name": str(row["split_name"]),
        }
    return out


def load_prediction_rows(pool_path: Path, router: dict[str, dict[str, Any]]) -> pd.DataFrame:
    usecols = ["model_id", "candidate", "dataset", "split_name", "Variant_ID", "label", "score", "source_file"]
    chunks = []
    wanted_ids = {spec["model_id"] for spec in router.values()}
    for chunk in pd.read_csv(pool_path, usecols=lambda col: col in usecols, chunksize=250_000):
        chunk = chunk[chunk["model_id"].astype(str).isin(wanted_ids)]
        chunk = chunk[chunk["dataset"].astype(str).isin(PANELS)]
        if not chunk.empty:
            chunks.append(chunk)
    if not chunks:
        raise RuntimeError(f"No current router prediction rows found in {pool_path}")
    rows = pd.concat(chunks, ignore_index=True)
    frames = []
    for panel, spec in router.items():
        sub = rows[
            (rows["dataset"].astype(str) == panel)
            & (rows["model_id"].astype(str) == spec["model_id"])
            & (rows["split_name"].astype(str) == spec["split_name"])
        ].copy()
        if sub.empty and panel in PANEL_SPLITS:
            sub = rows[
                (rows["dataset"].astype(str) == panel)
                & (rows["model_id"].astype(str) == spec["model_id"])
                & (rows["split_name"].astype(str) == PANEL_SPLITS[panel])
            ].copy()
        sub = (
            sub.groupby(["dataset", "model_id", "candidate", "Variant_ID"], as_index=False)
            .agg(label=("label", "first"), score=("score", "mean"), split_name=("split_name", "first"), source_file=("source_file", "first"))
        )
        frames.append(sub)
    out = pd.concat(frames, ignore_index=True)
    out["label"] = pd.to_numeric(out["label"]).astype(int)
    out["score"] = pd.to_numeric(out["score"]).astype(float)
    return out


def load_raw_panel(panel: str) -> pd.DataFrame:
    path = DATA_DIR / f"YARISMA_TRAIN_{panel}.csv"
    df = pd.read_csv(path)
    df["Variant_ID"] = df["Variant_ID"].astype(str)
    return df


def family_of(col: str) -> str:
    if col.startswith("AL_"):
        return "AL"
    if col.startswith("EK_"):
        return "EK"
    if col.startswith("CAT_"):
        return "CAT"
    if col.startswith("AA_"):
        return "AA"
    return "OTHER"


def add_row_aggregates(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    for prefix in ("AL_", "EK_"):
        cols = [col for col in raw.columns if col.startswith(prefix)]
        matrix = raw[cols].apply(pd.to_numeric, errors="coerce") if cols else pd.DataFrame(index=raw.index)
        tag = prefix[:-1]
        out[f"FE_AUDIT_{tag}_missing_rate"] = matrix.isna().mean(axis=1).fillna(0.0)
        out[f"FE_AUDIT_{tag}_zero_rate"] = matrix.fillna(0.0).eq(0.0).mean(axis=1).fillna(0.0)
        out[f"FE_AUDIT_{tag}_mean"] = matrix.mean(axis=1).fillna(0.0)
        out[f"FE_AUDIT_{tag}_median"] = matrix.median(axis=1).fillna(0.0)
        out[f"FE_AUDIT_{tag}_std"] = matrix.std(axis=1).fillna(0.0)
        out[f"FE_AUDIT_{tag}_max"] = matrix.max(axis=1).fillna(0.0)
        out[f"FE_AUDIT_{tag}_min"] = matrix.min(axis=1).fillna(0.0)
        out[f"FE_AUDIT_{tag}_high_count"] = matrix.gt(0.9).sum(axis=1).astype(float)
        out[f"FE_AUDIT_{tag}_low_count"] = matrix.le(1e-6).sum(axis=1).astype(float)
    cat_cols = [col for col in raw.columns if col.startswith("CAT_")]
    aa_cols = [col for col in raw.columns if col.startswith("AA_")]
    out["FE_AUDIT_CAT_missing_count"] = raw[cat_cols].isna().sum(axis=1).astype(float) if cat_cols else 0.0
    out["FE_AUDIT_AA_missing_count"] = raw[aa_cols].isna().sum(axis=1).astype(float) if aa_cols else 0.0
    if {"AA_1", "AA_2"}.issubset(raw.columns):
        out["FE_AUDIT_AA_pair"] = raw["AA_1"].astype("string").fillna("NA") + ">" + raw["AA_2"].astype("string").fillna("NA")
    if {"CAT_3", "CAT_4"}.issubset(raw.columns):
        out["FE_AUDIT_CAT_34_pair"] = raw["CAT_3"].astype("string").fillna("NA") + "|" + raw["CAT_4"].astype("string").fillna("NA")
    return out


def cohen_d(a: pd.Series, b: pd.Series) -> float:
    av = pd.to_numeric(a, errors="coerce").dropna().astype(float)
    bv = pd.to_numeric(b, errors="coerce").dropna().astype(float)
    if len(av) < 2 or len(bv) < 2:
        return 0.0
    pooled = np.sqrt((av.var(ddof=1) + bv.var(ddof=1)) / 2.0)
    if not np.isfinite(pooled) or pooled == 0:
        return 0.0
    return float((av.mean() - bv.mean()) / pooled)


def compare_numeric(panel_df: pd.DataFrame, panel: str, top_n: int) -> pd.DataFrame:
    numeric_cols = [
        col
        for col in panel_df.columns
        if col not in {"Variant_ID", "Label", "label", "score", "prediction", "error_type", "dataset", "model_id", "candidate", "split_name", "source_file"}
        and (panel_df[col].dtype.kind in "biufc" or col.startswith(("AL_", "EK_", "FE_AUDIT_")))
    ]
    rows = []
    comparisons = [("FP", "TN", "false_positive_signature"), ("FN", "TP", "false_negative_signature")]
    for left, right, comparison in comparisons:
        left_df = panel_df[panel_df["error_type"] == left]
        right_df = panel_df[panel_df["error_type"] == right]
        if left_df.empty or right_df.empty:
            continue
        for col in numeric_cols:
            l = pd.to_numeric(left_df[col], errors="coerce")
            r = pd.to_numeric(right_df[col], errors="coerce")
            row = {
                "panel": panel,
                "comparison": comparison,
                "feature": col,
                "feature_family": family_of(col),
                "left_group": left,
                "right_group": right,
                "left_n": int(len(left_df)),
                "right_n": int(len(right_df)),
                "left_missing_rate": float(l.isna().mean()),
                "right_missing_rate": float(r.isna().mean()),
                "missing_rate_diff": float(l.isna().mean() - r.isna().mean()),
                "left_mean": float(l.mean()) if l.notna().any() else 0.0,
                "right_mean": float(r.mean()) if r.notna().any() else 0.0,
                "left_median": float(l.median()) if l.notna().any() else 0.0,
                "right_median": float(r.median()) if r.notna().any() else 0.0,
                "cohen_d": cohen_d(l, r),
            }
            row["signature_score"] = abs(row["cohen_d"]) + 0.65 * abs(row["missing_rate_diff"])
            rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return (
        out.sort_values(["panel", "comparison", "signature_score"], ascending=[True, True, False])
        .groupby(["panel", "comparison"], as_index=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def compare_categorical(panel_df: pd.DataFrame, panel: str, top_n: int) -> pd.DataFrame:
    cat_cols = [
        col
        for col in panel_df.columns
        if col.startswith(("CAT_", "AA_", "FE_AUDIT_AA_pair", "FE_AUDIT_CAT_34_pair"))
    ]
    rows = []
    for left, right, comparison in [("FP", "TN", "false_positive_signature"), ("FN", "TP", "false_negative_signature")]:
        left_df = panel_df[panel_df["error_type"] == left]
        right_df = panel_df[panel_df["error_type"] == right]
        if left_df.empty or right_df.empty:
            continue
        for col in cat_cols:
            lv = left_df[col].astype("string").fillna("NA")
            rv = right_df[col].astype("string").fillna("NA")
            all_values = set(lv.value_counts().head(20).index.astype(str)) | set(rv.value_counts().head(20).index.astype(str))
            for value in all_values:
                left_rate = float((lv.astype(str) == value).mean())
                right_rate = float((rv.astype(str) == value).mean())
                support = int((lv.astype(str) == value).sum() + (rv.astype(str) == value).sum())
                if support < 3:
                    continue
                rows.append(
                    {
                        "panel": panel,
                        "comparison": comparison,
                        "feature": col,
                        "feature_family": family_of(col),
                        "value": value,
                        "left_group": left,
                        "right_group": right,
                        "left_rate": left_rate,
                        "right_rate": right_rate,
                        "rate_diff": left_rate - right_rate,
                        "support": support,
                        "signature_score": abs(left_rate - right_rate) * np.log1p(support),
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return (
        out.sort_values(["panel", "comparison", "signature_score"], ascending=[True, True, False])
        .groupby(["panel", "comparison"], as_index=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def family_summary(numeric: pd.DataFrame, categorical: pd.DataFrame) -> pd.DataFrame:
    frames = []
    if not numeric.empty:
        frames.append(
            numeric.groupby(["panel", "comparison", "feature_family"], as_index=False).agg(
                numeric_feature_hits=("feature", "nunique"),
                max_numeric_signature=("signature_score", "max"),
                mean_numeric_signature=("signature_score", "mean"),
            )
        )
    if not categorical.empty:
        frames.append(
            categorical.groupby(["panel", "comparison", "feature_family"], as_index=False).agg(
                categorical_value_hits=("value", "count"),
                max_categorical_signature=("signature_score", "max"),
                mean_categorical_signature=("signature_score", "mean"),
            )
        )
    if not frames:
        return pd.DataFrame()
    out = frames[0]
    for frame in frames[1:]:
        out = out.merge(frame, on=["panel", "comparison", "feature_family"], how="outer")
    return out.fillna(0.0).sort_values(["panel", "comparison", "max_numeric_signature"], ascending=[True, True, False])


def feature_ideas(numeric: pd.DataFrame, categorical: pd.DataFrame, family: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for panel in PANELS:
        for comparison in ("false_positive_signature", "false_negative_signature"):
            top_num = numeric[(numeric["panel"] == panel) & (numeric["comparison"] == comparison)].head(12)
            top_cat = categorical[(categorical["panel"] == panel) & (categorical["comparison"] == comparison)].head(8)
            if not top_num.empty:
                rows.append(
                    {
                        "panel": panel,
                        "priority": 1 if comparison == "false_positive_signature" else 2,
                        "tactic": f"{comparison}_numeric_rank_bins",
                        "candidate_feature_recipe": "rank/bin/extreme-count transforms for top shifted AL/EK/FE_AUDIT features",
                        "top_evidence": ", ".join(top_num["feature"].astype(str).head(6)),
                        "expected_effect": "reduce false positives / improve MCC" if comparison == "false_positive_signature" else "recover false negatives without exploding FP",
                        "risk": "medium; must be fit inside train fold to avoid distribution peeking",
                    }
                )
            if not top_cat.empty:
                rows.append(
                    {
                        "panel": panel,
                        "priority": 2,
                        "tactic": f"{comparison}_categorical_frequency_flags",
                        "candidate_feature_recipe": "train-fold category frequency / rare-category flags for enriched AA/CAT pairs",
                        "top_evidence": ", ".join((top_cat["feature"].astype(str) + "=" + top_cat["value"].astype(str)).head(5)),
                        "expected_effect": "separate recurring error categories from true negatives/positives",
                        "risk": "medium; frequency maps must be trained without lockbox labels",
                    }
                )
    if not family.empty:
        top_family = family.sort_values(
            ["max_numeric_signature", "max_categorical_signature"], ascending=False
        ).head(8)
        rows.append(
            {
                "panel": "MASTER+PAH",
                "priority": 1,
                "tactic": "family_signature_guard",
                "candidate_feature_recipe": "second-stage guarded threshold using score margin plus AL/EK/CAT/AA family signature aggregates",
                "top_evidence": "; ".join(
                    f"{r.panel}/{r.comparison}/{r.feature_family}" for r in top_family.itertuples(index=False)
                ),
                "expected_effect": "raise precision/specificity while keeping PAH recall guard",
                "risk": "low-medium; guard must only flip positive predictions and be tuned OOF",
            }
        )
    return pd.DataFrame(rows).sort_values(["priority", "panel", "tactic"]).reset_index(drop=True)


def write_report(
    path: Path,
    router: dict[str, dict[str, Any]],
    metrics_df: pd.DataFrame,
    ideas: pd.DataFrame,
    numeric: pd.DataFrame,
    categorical: pd.DataFrame,
) -> None:
    lines = [
        "# MASTER + PAH Error Signature Analysis",
        "",
        "Bu analiz final rapor degil; yeni skor denemesi icin hata imzasi cikarir.",
        "",
        "## Current Router Members",
        "",
    ]
    for panel, spec in router.items():
        lines.append(f"- {panel}: `{spec['model_id']}`, threshold `{spec['threshold']}`")
    lines.extend(["", "## Metrics", "", metrics_df.to_markdown(index=False), "", "## Next Experiment Queue", ""])
    if ideas.empty:
        lines.append("No strong feature ideas were detected.")
    else:
        lines.append(ideas.head(12).to_markdown(index=False))
    lines.extend(["", "## Top Numeric Signatures", ""])
    lines.append(numeric.head(20).to_markdown(index=False) if not numeric.empty else "No numeric signature rows.")
    lines.extend(["", "## Top Categorical Signatures", ""])
    lines.append(categorical.head(20).to_markdown(index=False) if not categorical.empty else "No categorical signature rows.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(args.output_dir)
    router = load_router_members(args.router_best)
    pred_rows = load_prediction_rows(args.prediction_pool, router)

    panel_frames = []
    metric_rows = []
    for panel in PANELS:
        raw = add_row_aggregates(load_raw_panel(panel))
        spec = router[panel]
        sub = pred_rows[(pred_rows["dataset"].astype(str) == panel) & (pred_rows["model_id"].astype(str) == spec["model_id"])].copy()
        joined = sub.merge(raw, on="Variant_ID", how="left", suffixes=("", "_raw"))
        joined["prediction"] = (joined["score"].to_numpy() >= spec["threshold"]).astype(int)
        joined["error_type"] = np.select(
            [
                (joined["label"] == 1) & (joined["prediction"] == 1),
                (joined["label"] == 0) & (joined["prediction"] == 0),
                (joined["label"] == 0) & (joined["prediction"] == 1),
                (joined["label"] == 1) & (joined["prediction"] == 0),
            ],
            ["TP", "TN", "FP", "FN"],
            default="UNKNOWN",
        )
        joined["score_margin"] = (joined["score"] - spec["threshold"]).abs()
        joined["signed_margin"] = joined["score"] - spec["threshold"]
        metric = metrics(joined["label"].to_numpy(), joined["score"].to_numpy(), spec["threshold"])
        metric.update({"panel": panel, "model_id": spec["model_id"], "candidate": spec["candidate"]})
        metric_rows.append(metric)
        panel_frames.append(joined)

    error_rows = pd.concat(panel_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metric_rows)
    numeric = compare_numeric(error_rows, "ALL", args.top_n)
    # Keep panel-specific top rows too; the ALL call above is not used, but panel loops preserve clearer ranking.
    numeric = pd.concat([compare_numeric(error_rows[error_rows["dataset"] == p].copy(), p, args.top_n) for p in PANELS], ignore_index=True)
    categorical = pd.concat([compare_categorical(error_rows[error_rows["dataset"] == p].copy(), p, args.top_n) for p in PANELS], ignore_index=True)
    families = family_summary(numeric, categorical)
    ideas = feature_ideas(numeric, categorical, families)

    output_cols = [
        "dataset",
        "Variant_ID",
        "label",
        "score",
        "prediction",
        "error_type",
        "score_margin",
        "signed_margin",
        "model_id",
        "candidate",
        "split_name",
    ]
    error_rows[output_cols].to_csv(dirs["metrics"] / "panel_error_rows.csv", index=False)
    metrics_df.to_csv(dirs["metrics"] / "panel_error_metrics.csv", index=False)
    numeric.to_csv(dirs["metrics"] / "numeric_error_signatures.csv", index=False)
    categorical.to_csv(dirs["metrics"] / "categorical_error_signatures.csv", index=False)
    families.to_csv(dirs["metrics"] / "feature_family_error_summary.csv", index=False)
    ideas.to_csv(dirs["metrics"] / "next_experiment_queue.csv", index=False)
    (dirs["metrics"] / "router_members.json").write_text(json.dumps(router, indent=2), encoding="utf-8")
    write_report(dirs["reports"] / "master_pah_error_signature_summary.md", router, metrics_df, ideas, numeric, categorical)


if __name__ == "__main__":
    main()
