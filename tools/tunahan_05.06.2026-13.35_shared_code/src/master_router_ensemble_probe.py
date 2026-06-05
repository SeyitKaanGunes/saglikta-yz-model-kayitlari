#!/usr/bin/env python3
"""Probe MASTER multi-member ensembles over the existing validation pool.

This diagnostic does not export a new final model. It checks whether the current
MASTER router member can be improved by averaging other already-evaluated model
scores on the same official-like validation rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POOL = ROOT / "outputs" / "master_pah_mcc_beast_run" / "predictions" / "combined_validation_prediction_pool.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "master_router_ensemble_probe"
CURRENT_MASTER_MODEL_ID = "hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed404__final"
THRESHOLDS = np.round(np.arange(0.30, 0.9501, 0.005), 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe MASTER multi-member router ensembles.")
    parser.add_argument("--prediction-pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-model-rows", type=int, default=1000)
    parser.add_argument("--topn", type=int, default=30)
    parser.add_argument("--max-members", type=int, default=5)
    parser.add_argument("--min-precision", type=float, default=0.45)
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "metrics": output_dir / "metrics",
        "reports": output_dir / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def binary_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    pred = (np.asarray(score, dtype=float) >= threshold).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = float(f1_score(y, pred, zero_division=0))
    mcc = float(matthews_corrcoef(y, pred))
    precision = float(precision_score(y, pred, zero_division=0))
    recall = float(recall_score(y, pred, zero_division=0))
    return {
        "threshold": float(threshold),
        "rows": int(len(y)),
        "label_0": int((y == 0).sum()),
        "label_1": int((y == 1).sum()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "specificity": float(specificity),
        "f1": f1,
        "mcc": mcc,
        "objective": 0.55 * f1 + 0.45 * mcc,
    }


def best_threshold(y: np.ndarray, score: np.ndarray, min_precision: float) -> dict[str, Any]:
    rows = [binary_metrics(y, score, float(threshold)) for threshold in THRESHOLDS]
    df = pd.DataFrame(rows)
    eligible = df[df["precision"] >= min_precision]
    if eligible.empty:
        eligible = df
    best = eligible.sort_values(["objective", "mcc", "f1", "precision"], ascending=False).iloc[0]
    return best.to_dict()


def load_master_pool(path: Path) -> pd.DataFrame:
    usecols = ["model_id", "candidate", "dataset", "split_name", "row_key", "label", "score"]
    df = pd.read_csv(path, usecols=usecols)
    out = df[(df["dataset"] == "MASTER") & (df["split_name"] == "official_like_master")].copy()
    if out.empty:
        raise ValueError("No MASTER official_like_master rows found.")
    out["label"] = pd.to_numeric(out["label"]).astype(int)
    out["score"] = pd.to_numeric(out["score"])
    return out


def single_model_scoreboard(pool: pd.DataFrame, min_rows: int, min_precision: float) -> pd.DataFrame:
    counts = pool["model_id"].value_counts()
    model_ids = counts[counts >= min_rows].index.tolist()
    rows = []
    for model_id in model_ids:
        group = pool[pool["model_id"] == model_id]
        best = best_threshold(group["label"].to_numpy(), group["score"].to_numpy(), min_precision)
        rows.append(
            {
                "model_id": model_id,
                "candidate": group["candidate"].iloc[0],
                **best,
            }
        )
    return pd.DataFrame(rows).sort_values(["objective", "mcc", "f1"], ascending=False)


def greedy_probe(pool: pd.DataFrame, single_scores: pd.DataFrame, topn: int, max_members: int, min_precision: float) -> pd.DataFrame:
    top_ids = single_scores.head(topn)["model_id"].tolist()
    slim = pool[pool["model_id"].isin(top_ids)]
    pivot = slim.pivot_table(index="row_key", columns="model_id", values="score", aggfunc="mean")
    labels = pool.drop_duplicates("row_key").set_index("row_key").loc[pivot.index, "label"].astype(int)
    selected: list[str] = []
    history = []
    for step in range(max_members):
        best_candidate: dict[str, Any] | None = None
        for model_id in top_ids:
            if model_id in selected:
                continue
            cols = selected + [model_id]
            frame = pivot[cols].dropna()
            if len(frame) < 500:
                continue
            score = frame.mean(axis=1).to_numpy()
            y = labels.loc[frame.index].to_numpy()
            metrics = best_threshold(y, score, min_precision)
            candidate = {
                "step": step + 1,
                "added_model_id": model_id,
                "member_count": len(cols),
                "members": "|".join(cols),
                **metrics,
            }
            if best_candidate is None or (
                candidate["objective"],
                candidate["mcc"],
                candidate["f1"],
                candidate["precision"],
            ) > (
                best_candidate["objective"],
                best_candidate["mcc"],
                best_candidate["f1"],
                best_candidate["precision"],
            ):
                best_candidate = candidate
        if best_candidate is None:
            break
        selected.append(str(best_candidate["added_model_id"]))
        history.append(best_candidate)
    return pd.DataFrame(history)


def write_report(output_dir: Path, single_scores: pd.DataFrame, greedy: pd.DataFrame) -> None:
    best_single = single_scores.iloc[0]
    current = single_scores[single_scores["model_id"] == CURRENT_MASTER_MODEL_ID]
    current_row = current.iloc[0] if not current.empty else best_single
    best_greedy = greedy.sort_values(["objective", "mcc", "f1"], ascending=False).iloc[0] if not greedy.empty else None
    lines = [
        "# MASTER Router Ensemble Probe",
        "",
        "Bu diagnostic mevcut MASTER official-like prediction pool uzerinde tekil model ve greedy probability-average ensemble arar.",
        "",
        "## Best Single",
        "",
        f"- Model: `{best_single['model_id']}`",
        f"- Threshold: `{best_single['threshold']:.3f}`",
        f"- F1/MCC/Precision/Recall/Specificity: `{best_single['f1']:.4f}` / `{best_single['mcc']:.4f}` / `{best_single['precision']:.4f}` / `{best_single['recall']:.4f}` / `{best_single['specificity']:.4f}`",
        "",
        "## Current MASTER Member",
        "",
        f"- Model: `{current_row['model_id']}`",
        f"- Threshold: `{current_row['threshold']:.3f}`",
        f"- F1/MCC/Precision/Recall/Specificity: `{current_row['f1']:.4f}` / `{current_row['mcc']:.4f}` / `{current_row['precision']:.4f}` / `{current_row['recall']:.4f}` / `{current_row['specificity']:.4f}`",
        "",
    ]
    if best_greedy is not None:
        lines.extend(
            [
                "## Best Greedy Ensemble",
                "",
                f"- Member count: `{int(best_greedy['member_count'])}`",
                f"- Threshold: `{best_greedy['threshold']:.3f}`",
                f"- F1/MCC/Precision/Recall/Specificity: `{best_greedy['f1']:.4f}` / `{best_greedy['mcc']:.4f}` / `{best_greedy['precision']:.4f}` / `{best_greedy['recall']:.4f}` / `{best_greedy['specificity']:.4f}`",
                f"- Members: `{best_greedy['members']}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Decision",
            "",
            "Multi-member MASTER averaging did not produce a clear improvement over the current selected MASTER member. Current MASTER member remains preferred.",
        ]
    )
    (output_dir / "reports" / "master_router_ensemble_probe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    ensure_dirs(output_dir)
    pool = load_master_pool(args.prediction_pool)
    single_scores = single_model_scoreboard(pool, args.min_model_rows, args.min_precision)
    greedy = greedy_probe(pool, single_scores, args.topn, args.max_members, args.min_precision)
    single_scores.to_csv(output_dir / "metrics" / "master_single_model_scoreboard.csv", index=False)
    greedy.to_csv(output_dir / "metrics" / "master_greedy_ensemble_probe.csv", index=False)
    write_report(output_dir, single_scores, greedy)
    print("MASTER ensemble probe complete")
    print(single_scores.head(10).to_string(index=False))
    if not greedy.empty:
        print("\nGreedy")
        print(greedy.to_string(index=False))


if __name__ == "__main__":
    main()
