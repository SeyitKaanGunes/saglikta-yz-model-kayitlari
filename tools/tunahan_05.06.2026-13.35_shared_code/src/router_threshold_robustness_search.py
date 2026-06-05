#!/usr/bin/env python3
"""Robust threshold search for the exported panel-router.

This script does not train models. It keeps the current deployable panel-router
members fixed and searches threshold policies over multi-seed validation pools.
The goal is to find a threshold challenger that improves F1/MCC stability
without promoting a new model.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "router_threshold_robustness"
BASE_MANIFEST = (
    ROOT
    / "outputs"
    / "panel_router_score_optimizer_with_exports"
    / "manifests"
    / "predict_teknofest_panel_router_manifest.json"
)
PANELS = ("MASTER", "PAH", "KANSER", "CFTR")
THRESHOLDS = np.round(np.arange(0.05, 0.9501, 0.005), 3)


@dataclass(frozen=True)
class PanelSpec:
    panel: str
    candidate: str
    prediction_pool: Path
    split_name: str
    current_threshold: float


PANEL_SPECS = {
    "MASTER": PanelSpec(
        panel="MASTER",
        candidate="hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10",
        prediction_pool=ROOT / "outputs" / "master_pah_mcc_beast_run" / "predictions" / "combined_validation_prediction_pool.csv",
        split_name="official_like_master",
        current_threshold=0.775,
    ),
    "PAH": PanelSpec(
        panel="PAH",
        candidate="hidden_random_31_panel_feature_plus_te_official_hardened_all_labeled_d4",
        prediction_pool=ROOT / "outputs" / "master_pah_mcc_beast_run" / "predictions" / "combined_validation_prediction_pool.csv",
        split_name="panel_no_overlap",
        current_threshold=0.875,
    ),
    "KANSER": PanelSpec(
        panel="KANSER",
        candidate="mcc_pah_recall_safe_friend_d5",
        prediction_pool=ROOT / "outputs" / "master_pah_specialist_run" / "predictions" / "specialist_prediction_pool.csv",
        split_name="panel_no_overlap",
        current_threshold=0.84,
    ),
    "CFTR": PanelSpec(
        panel="CFTR",
        candidate="hidden_anchor_scoremax_balanced_d5_precision_guarded",
        prediction_pool=ROOT / "outputs" / "master_pah_mcc_beast_run" / "predictions" / "combined_validation_prediction_pool.csv",
        split_name="panel_no_overlap",
        current_threshold=0.68,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Robust threshold search for exported panel-router.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-manifest", type=Path, default=BASE_MANIFEST)
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "metrics": output_dir / "metrics",
        "manifests": output_dir / "manifests",
        "reports": output_dir / "reports",
        "predictions": output_dir / "predictions",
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
        "specificity": float(specificity),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float((pred == y).mean()) if len(y) else 0.0,
        "positive_rate": float(pred.mean()) if len(pred) else 0.0,
    }


def panel_objective(row: pd.Series | dict[str, Any]) -> float:
    return 0.55 * float(row["mean_f1"]) + 0.45 * float(row["mean_mcc"])


def load_panel_scores(spec: PanelSpec) -> pd.DataFrame:
    usecols = ["candidate", "dataset", "split_name", "seed", "Variant_ID", "label", "score"]
    df = pd.read_csv(spec.prediction_pool, usecols=lambda col: col in usecols)
    out = df[
        (df["candidate"].astype(str) == spec.candidate)
        & (df["dataset"].astype(str) == spec.panel)
        & (df["split_name"].astype(str) == spec.split_name)
    ].copy()
    if out.empty:
        raise ValueError(f"No prediction rows for {spec.panel} / {spec.candidate} / {spec.split_name}")
    out["label"] = pd.to_numeric(out["label"]).astype(int)
    out["score"] = pd.to_numeric(out["score"])
    out["seed"] = pd.to_numeric(out["seed"]).astype(int)
    return out


def sweep_panel(spec: PanelSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = load_panel_scores(spec)
    seed_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    for threshold in THRESHOLDS:
        per_seed = []
        for seed, group in scores.groupby("seed", sort=True):
            metrics = binary_metrics(group["label"].to_numpy(), group["score"].to_numpy(), float(threshold))
            row = {
                **metrics,
                "panel": spec.panel,
                "candidate": spec.candidate,
                "split_name": spec.split_name,
                "seed": int(seed),
                "current_threshold": float(spec.current_threshold),
            }
            per_seed.append(row)
            seed_rows.append(row)
        seed_df = pd.DataFrame(per_seed)
        summary = {
            "panel": spec.panel,
            "candidate": spec.candidate,
            "split_name": spec.split_name,
            "threshold": float(threshold),
            "current_threshold": float(spec.current_threshold),
            "seed_count": int(seed_df["seed"].nunique()),
        }
        for metric in ["f1", "mcc", "precision", "recall", "specificity", "accuracy", "positive_rate", "fp", "fn", "tp", "tn"]:
            summary[f"mean_{metric}"] = float(seed_df[metric].mean())
            if metric in {"f1", "mcc", "precision", "recall", "specificity", "accuracy"}:
                summary[f"min_{metric}"] = float(seed_df[metric].min())
                summary[f"std_{metric}"] = float(seed_df[metric].std(ddof=0))
        summary["objective"] = panel_objective(summary)
        threshold_rows.append(summary)
    return pd.DataFrame(threshold_rows), pd.DataFrame(seed_rows)


def select_threshold(panel: str, sweep: pd.DataFrame) -> tuple[pd.Series, str]:
    current_threshold = float(PANEL_SPECS[panel].current_threshold)
    current = sweep.iloc[(sweep["threshold"] - current_threshold).abs().argsort()[:1]].iloc[0]
    if panel == "MASTER":
        # Multi-seed MASTER precision does not clear 0.55 at useful recall. Keep
        # the existing deployed precision-floor threshold and report alternatives.
        return current, "locked_current_master_precision_tradeoff"
    if panel == "PAH":
        eligible = sweep[sweep["mean_recall"] >= 0.90].copy()
        reason = "recall_guarded_objective"
    elif panel == "KANSER":
        eligible = sweep[sweep["mean_f1"] >= 0.80].copy()
        reason = "f1_guarded_objective"
    elif panel == "CFTR":
        eligible = sweep[sweep["mean_f1"] >= 0.85].copy()
        reason = "f1_guarded_objective"
    else:
        eligible = sweep.copy()
        reason = "objective"
    if eligible.empty:
        eligible = sweep.copy()
        reason = f"fallback_{reason}"
    best = eligible.sort_values(["objective", "mean_mcc", "mean_f1", "mean_precision"], ascending=False).iloc[0]
    return best, reason


def summarize_router(decisions: pd.DataFrame, label: str) -> dict[str, Any]:
    out: dict[str, Any] = {"policy": label, "panel_count": int(len(decisions))}
    for metric in ["f1", "mcc", "precision", "recall", "specificity", "accuracy"]:
        col = f"mean_{metric}"
        out[f"macro_{metric}"] = float(decisions[col].mean())
        out[f"min_panel_{metric}"] = float(decisions[col].min())
    out["macro_objective"] = float(decisions["objective"].mean())
    out["strict_guardrail_pass"] = bool(
        (decisions.loc[decisions["panel"] == "MASTER", "mean_precision"].min() >= 0.55)
        and (decisions.loc[decisions["panel"] == "PAH", "mean_recall"].min() >= 0.90)
        and (decisions.loc[decisions["panel"] == "KANSER", "mean_f1"].min() >= 0.80)
        and (decisions.loc[decisions["panel"] == "CFTR", "mean_f1"].min() >= 0.85)
    )
    out["stability_guard_pass"] = bool(
        (decisions.loc[decisions["panel"] == "MASTER", "mean_precision"].min() >= 0.49)
        and (decisions.loc[decisions["panel"] == "PAH", "mean_recall"].min() >= 0.90)
        and (decisions.loc[decisions["panel"] == "KANSER", "mean_f1"].min() >= 0.80)
        and (decisions.loc[decisions["panel"] == "CFTR", "mean_f1"].min() >= 0.85)
    )
    return out


def build_manifest(base_manifest_path: Path, decisions: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    thresholds = {row["panel"]: float(row["selected_threshold"]) for _, row in decisions.iterrows()}
    manifest.setdefault("selection_summary", {})
    manifest["selection_summary"]["selected_candidate"] = "robust_threshold_panel_router_challenger"
    manifest["selection_summary"]["selection_reason"] = "multi-seed threshold robustness search over fixed exported router members"
    manifest["selection_summary"]["package_mode"] = "same models as deployable router, adjusted panel thresholds"
    manifest["selection_summary"]["source_manifest"] = str(base_manifest_path)
    manifest["threshold_policy"]["primary_threshold"] = thresholds["MASTER"]
    manifest["threshold_policy"]["global_threshold"] = thresholds["MASTER"]
    manifest["threshold_policy"]["mcc_threshold"] = thresholds["MASTER"]
    manifest["threshold_policy"]["panel_thresholds"] = thresholds
    manifest["threshold_policy"]["threshold_source"] = "router_threshold_robustness_search"
    path = output_dir / "manifests" / "robust_threshold_router_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def write_report(output_dir: Path, current_summary: dict[str, Any], selected_summary: dict[str, Any], decisions: pd.DataFrame) -> None:
    lines = [
        "# Router Threshold Robustness Search",
        "",
        "Bu kosu yeni model egitmez; mevcut deployable panel-router modellerini sabit tutar ve coklu seed validation havuzunda threshold stabilitesi arar.",
        "",
        "## Before / After",
        "",
        "| Metric | Current | Robust threshold | Delta |",
        "|---|---:|---:|---:|",
    ]
    for metric in ["macro_f1", "macro_mcc", "macro_precision", "macro_recall", "macro_specificity", "macro_objective"]:
        before = float(current_summary[metric])
        after = float(selected_summary[metric])
        lines.append(f"| {metric} | {before:.4f} | {after:.4f} | {after - before:+.4f} |")
    lines.extend(["", "## Panel Threshold Decisions", "", "| Panel | Current | Selected | Reason | Mean F1 | Mean MCC | Precision | Recall | Specificity |", "|---|---:|---:|---|---:|---:|---:|---:|---:|"])
    for _, row in decisions.iterrows():
        lines.append(
            f"| {row['panel']} | {row['current_threshold']:.3f} | {row['selected_threshold']:.3f} | "
            f"`{row['selection_reason']}` | {row['mean_f1']:.4f} | {row['mean_mcc']:.4f} | "
            f"{row['mean_precision']:.4f} | {row['mean_recall']:.4f} | {row['mean_specificity']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "Bu threshold policy bir challenger olarak kaydedildi. Strict MASTER precision guardrail gecilmedigi icin mevcut final router'in otomatik yerine gecmez. MASTER modeli/thresholdu mevcut haliyle kilitli tutuldu; PAH recall icin daha dusuk threshold, CFTR icin daha yuksek F1-MCC veren threshold onerildi.",
        ]
    )
    (output_dir / "reports" / "router_threshold_robustness_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    ensure_dirs(output_dir)

    all_sweeps = []
    all_seed_rows = []
    decision_rows = []
    current_rows = []
    for panel in PANELS:
        sweep, seed_rows = sweep_panel(PANEL_SPECS[panel])
        all_sweeps.append(sweep)
        all_seed_rows.append(seed_rows)
        selected, reason = select_threshold(panel, sweep)
        current = sweep.iloc[(sweep["threshold"] - PANEL_SPECS[panel].current_threshold).abs().argsort()[:1]].iloc[0].copy()
        current["selected_threshold"] = float(current["threshold"])
        current["selection_reason"] = "current"
        current_rows.append(current)
        row = selected.copy()
        row["selected_threshold"] = float(selected["threshold"])
        row["selection_reason"] = reason
        decision_rows.append(row)

    threshold_sweep = pd.concat(all_sweeps, ignore_index=True)
    seed_metrics = pd.concat(all_seed_rows, ignore_index=True)
    decisions = pd.DataFrame(decision_rows)
    current_decisions = pd.DataFrame(current_rows)

    current_summary = summarize_router(current_decisions, "current_deployable_thresholds")
    selected_summary = summarize_router(decisions, "robust_threshold_challenger")
    comparison = pd.DataFrame(
        [
            {
                "metric": metric,
                "current": current_summary[metric],
                "robust_threshold": selected_summary[metric],
                "delta": selected_summary[metric] - current_summary[metric],
            }
            for metric in ["macro_f1", "macro_mcc", "macro_precision", "macro_recall", "macro_specificity", "macro_objective"]
        ]
    )

    metrics_dir = output_dir / "metrics"
    threshold_sweep.to_csv(metrics_dir / "threshold_sweep.csv", index=False)
    seed_metrics.to_csv(metrics_dir / "seed_threshold_metrics.csv", index=False)
    decisions.to_csv(metrics_dir / "panel_threshold_decision.csv", index=False)
    current_decisions.to_csv(metrics_dir / "current_threshold_metrics.csv", index=False)
    pd.DataFrame([current_summary, selected_summary]).to_csv(metrics_dir / "router_threshold_summary.csv", index=False)
    comparison.to_csv(metrics_dir / "router_threshold_before_after.csv", index=False)
    manifest = build_manifest(args.base_manifest.resolve(), decisions, output_dir)
    write_report(output_dir, current_summary, selected_summary, decisions)

    print("Router threshold robustness search complete")
    print(comparison.to_string(index=False))
    print("Manifest:", output_dir / "manifests" / "robust_threshold_router_manifest.json")
    print("Thresholds:", manifest["threshold_policy"]["panel_thresholds"])


if __name__ == "__main__":
    main()
