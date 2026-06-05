#!/usr/bin/env python3
"""Multi-seed validation for the MASTER signature guard challenger."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from router_signature_guard_probe import (
    PREDICTION_POOL,
    feature_columns,
    make_guard,
    metric_row,
    set_columns,
    signature_frame,
    choose_guard_threshold,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "router_signature_guard_multiseed"
MASTER_CANDIDATE = "hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10"
BASE_THRESHOLD = 0.775


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-seed MASTER signature guard validation.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prediction-pool", type=Path, default=PREDICTION_POOL)
    parser.add_argument("--candidate", default=MASTER_CANDIDATE)
    parser.add_argument("--base-threshold", type=float, default=BASE_THRESHOLD)
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {"metrics": output_dir / "metrics", "reports": output_dir / "reports", "predictions": output_dir / "predictions"}
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def load_master_candidate_rows(pool: Path, candidate: str) -> pd.DataFrame:
    usecols = ["model_id", "candidate", "dataset", "split_name", "seed", "Variant_ID", "label", "score"]
    chunks = []
    for chunk in pd.read_csv(pool, usecols=lambda col: col in usecols, chunksize=250_000):
        sub = chunk[
            (chunk["dataset"].astype(str) == "MASTER")
            & (chunk["candidate"].astype(str) == candidate)
            & (chunk["model_id"].astype(str).str.contains("__final", regex=False))
        ]
        if not sub.empty:
            chunks.append(sub)
    if not chunks:
        raise RuntimeError(f"No final MASTER rows found for candidate {candidate}")
    rows = pd.concat(chunks, ignore_index=True)
    rows["Variant_ID"] = rows["Variant_ID"].astype(str)
    rows["label"] = pd.to_numeric(rows["label"]).astype(int)
    rows["score"] = pd.to_numeric(rows["score"]).astype(float)
    rows["seed"] = pd.to_numeric(rows["seed"]).astype(int)
    return rows


def fit_eval_guard(panel_df: pd.DataFrame, model_type: str, base_threshold: float, model_id: str, seed: int) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    train = panel_df[panel_df["split_name"] == "balanced_like_train"].copy()
    eval_df = panel_df[panel_df["split_name"] == "official_like_master"].copy()
    rows = []
    grids = []
    pred_frames = []
    base_eval = eval_df["base_prediction"].to_numpy()
    rows.append(metric_row("MASTER", "official_like_master", "base_router", eval_df["label"].to_numpy(), base_eval, "baseline"))
    pos_train = train[train["base_prediction"] == 1].copy()
    pos_eval = eval_df[eval_df["base_prediction"] == 1].copy()
    if pos_train["label"].nunique() < 2 or pos_eval.empty:
        return rows, pd.DataFrame(), pd.DataFrame()
    num_cols, cat_cols = feature_columns(pos_train)
    guard = set_columns(make_guard(model_type), num_cols, cat_cols)
    guard.fit(pos_train[num_cols + cat_cols], pos_train["label"].astype(int))
    train_prob = guard.predict_proba(pos_train[num_cols + cat_cols])[:, 1]
    train_prob_all = pd.Series(1.0, index=train.index)
    train_prob_all.loc[pos_train.index] = train_prob
    guard_threshold, grid = choose_guard_threshold(
        train["label"].to_numpy(),
        train["base_prediction"].to_numpy(),
        train_prob_all.to_numpy(),
        recall_floor=0.90,
    )
    grid["model_id"] = model_id
    grid["seed"] = seed
    grid["guard_name"] = f"{model_type}_guard"
    grids.append(grid)
    eval_prob = guard.predict_proba(pos_eval[num_cols + cat_cols])[:, 1]
    eval_prob_all = pd.Series(1.0, index=eval_df.index)
    eval_prob_all.loc[pos_eval.index] = eval_prob
    guarded = eval_df["base_prediction"].to_numpy(copy=True)
    guarded[(eval_df["base_prediction"].to_numpy() == 1) & (eval_prob_all.to_numpy() < guard_threshold)] = 0
    guarded_row = metric_row(
        "MASTER",
        "official_like_master",
        f"{model_type}_guard",
        eval_df["label"].to_numpy(),
        guarded,
        f"model_id={model_id}; seed={seed}; guard_threshold={guard_threshold:.3f}",
    )
    guarded_row["guard_threshold"] = guard_threshold
    rows.append(guarded_row)
    pred = eval_df[["Variant_ID", "label", "score", "base_prediction"]].copy()
    pred["model_id"] = model_id
    pred["seed"] = seed
    pred["guard_name"] = f"{model_type}_guard"
    pred["keep_probability"] = eval_prob_all.to_numpy()
    pred["guard_threshold"] = guard_threshold
    pred["guarded_prediction"] = guarded
    pred_frames.append(pred)
    return rows, pd.concat(grids, ignore_index=True), pd.concat(pred_frames, ignore_index=True)


def annotate(rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    out["model_id"] = out["note"].str.extract(r"model_id=([^;]+)")
    out["seed"] = out["note"].str.extract(r"seed=([0-9]+)")
    base = out[out["guard_name"] == "base_router"].copy()
    # Base rows do not carry note metadata, so fill by order inside caller later when possible.
    return out


def summarize(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    pairs = []
    for (model_id, seed, guard_name), guard in seed_metrics[seed_metrics["guard_name"] != "base_router"].groupby(["model_id", "seed", "guard_name"]):
        base = seed_metrics[(seed_metrics["model_id"] == model_id) & (seed_metrics["seed"] == seed) & (seed_metrics["guard_name"] == "base_router")]
        if base.empty:
            continue
        base_row = base.iloc[0]
        guard_row = guard.iloc[0]
        pairs.append(
            {
                "guard_name": guard_name,
                "seeds": 1,
                "model_id": model_id,
                "seed": seed,
                "base_f1": base_row["f1"],
                "guard_f1": guard_row["f1"],
                "delta_f1": guard_row["f1"] - base_row["f1"],
                "base_mcc": base_row["mcc"],
                "guard_mcc": guard_row["mcc"],
                "delta_mcc": guard_row["mcc"] - base_row["mcc"],
                "base_precision": base_row["precision"],
                "guard_precision": guard_row["precision"],
                "delta_precision": guard_row["precision"] - base_row["precision"],
                "base_recall": base_row["recall"],
                "guard_recall": guard_row["recall"],
                "delta_recall": guard_row["recall"] - base_row["recall"],
                "base_fp": base_row["fp"],
                "guard_fp": guard_row["fp"],
                "base_fn": base_row["fn"],
                "guard_fn": guard_row["fn"],
                "guard_threshold": guard_row.get("guard_threshold", np.nan),
            }
        )
    paired = pd.DataFrame(pairs)
    if paired.empty:
        return paired
    grouped = (
        paired.groupby("guard_name", as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            mean_base_f1=("base_f1", "mean"),
            mean_guard_f1=("guard_f1", "mean"),
            mean_delta_f1=("delta_f1", "mean"),
            mean_base_mcc=("base_mcc", "mean"),
            mean_guard_mcc=("guard_mcc", "mean"),
            mean_delta_mcc=("delta_mcc", "mean"),
            mean_delta_precision=("delta_precision", "mean"),
            mean_delta_recall=("delta_recall", "mean"),
            f1_win_rate=("delta_f1", lambda x: float((x > 0).mean())),
            mcc_win_rate=("delta_mcc", lambda x: float((x > 0).mean())),
            both_win_rate=("delta_f1", lambda x: 0.0),
            mean_guard_threshold=("guard_threshold", "mean"),
            median_guard_threshold=("guard_threshold", "median"),
        )
    )
    for idx, row in grouped.iterrows():
        sub = paired[paired["guard_name"] == row["guard_name"]]
        grouped.loc[idx, "both_win_rate"] = float(((sub["delta_f1"] > 0) & (sub["delta_mcc"] > 0)).mean())
    grouped["selector_score"] = (
        0.46 * grouped["mean_guard_f1"]
        + 0.34 * grouped["mean_guard_mcc"]
        + 0.12 * grouped["mean_delta_f1"]
        + 0.08 * grouped["mean_delta_mcc"]
    )
    return grouped.sort_values(["selector_score", "mean_delta_f1", "mean_delta_mcc"], ascending=False), paired


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "No rows."
    display = df.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda value: f"{float(value):.4f}")
    lines = ["| " + " | ".join(display.columns) + " |", "| " + " | ".join(["---"] * len(display.columns)) + " |"]
    for row in display.astype(str).values.tolist():
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_report(path: Path, summary: pd.DataFrame, paired: pd.DataFrame) -> None:
    lines = [
        "# Router Signature Guard Multi-Seed Validation",
        "",
        "Goal: keep F1 as priority while checking whether MASTER guard also raises MCC across seeds.",
        "",
        "## Guard Stability Summary",
        "",
        markdown_table(summary),
        "",
        "## Per Seed Detail",
        "",
        markdown_table(paired.sort_values(["guard_name", "seed"]).head(40)),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(args.output_dir)
    rows = load_master_candidate_rows(args.prediction_pool, args.candidate)
    metric_rows = []
    grids = []
    preds = []
    for (model_id, seed), group in rows.groupby(["model_id", "seed"]):
        panel_df = signature_frame("MASTER", group, args.base_threshold)
        for model_type in ["logistic", "extratrees"]:
            metrics, grid, pred = fit_eval_guard(panel_df, model_type, args.base_threshold, str(model_id), int(seed))
            for row in metrics:
                row["model_id"] = str(model_id)
                row["seed"] = int(seed)
                row["base_threshold"] = args.base_threshold
            metric_rows.extend(metrics)
            if not grid.empty:
                grids.append(grid)
            if not pred.empty:
                preds.append(pred)
    seed_metrics = pd.DataFrame(metric_rows)
    summary, paired = summarize(seed_metrics)
    seed_metrics.to_csv(dirs["metrics"] / "seed_guard_metrics.csv", index=False)
    paired.to_csv(dirs["metrics"] / "paired_seed_deltas.csv", index=False)
    summary.to_csv(dirs["metrics"] / "guard_stability_summary.csv", index=False)
    if grids:
        pd.concat(grids, ignore_index=True).to_csv(dirs["metrics"] / "guard_threshold_grids.csv", index=False)
    if preds:
        pd.concat(preds, ignore_index=True).to_csv(dirs["predictions"] / "multiseed_guard_predictions.csv", index=False)
    write_report(dirs["reports"] / "router_signature_guard_multiseed_summary.md", summary, paired)


if __name__ == "__main__":
    main()
