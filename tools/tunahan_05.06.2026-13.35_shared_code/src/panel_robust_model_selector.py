#!/usr/bin/env python3
"""Select robust deployable panel-router members from all current prediction pools.

This is a faster, vectorized follow-up to the threshold-only challenger. It asks:
for each panel, among already evaluated model IDs with deployable artifacts, is
there a better single member + threshold than the current exported router member?
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from panel_router_score_optimizer import scan_model_artifacts


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "panel_robust_model_selector"
BASE_MANIFEST = (
    ROOT
    / "outputs"
    / "panel_router_score_optimizer_with_exports"
    / "manifests"
    / "predict_teknofest_panel_router_manifest.json"
)
PREDICTION_POOLS = [
    ROOT / "outputs" / "master_pah_mcc_beast_run" / "predictions" / "combined_validation_prediction_pool.csv",
    ROOT / "outputs" / "master_pah_specialist_run" / "predictions" / "specialist_prediction_pool.csv",
    ROOT / "outputs" / "integrated_tactical_night_run" / "night_run" / "predictions" / "final_prediction_pool.csv",
    ROOT / "outputs" / "hidden_test_strategy" / "night_run" / "predictions" / "validation_prediction_pool.csv",
]
ARTIFACT_ROOTS = [
    ROOT / "outputs" / "integrated_tactical_night_run" / "night_run",
    ROOT / "outputs" / "final_hidden_balance",
    ROOT / "outputs" / "hidden_test_strategy" / "night_run",
    ROOT / "outputs" / "unified_score_lab" / "experiments" / "night_run_final",
    ROOT / "outputs" / "panel_router_finalist_exports",
]
PANELS = ("MASTER", "PAH", "KANSER", "CFTR")
PANEL_SPLITS = {
    "MASTER": "official_like_master",
    "PAH": "panel_no_overlap",
    "KANSER": "panel_no_overlap",
    "CFTR": "panel_no_overlap",
}
MIN_ROWS = {
    "MASTER": 400,
    "PAH": 30,
    "KANSER": 40,
    "CFTR": 15,
}
CURRENT_MODEL_IDS = {
    "MASTER": "hidden_random_29_panel_feature_plus_te_panel_weighted_all_labeled_d5_advprune_top10__seed404__final",
    "PAH": "hidden_random_31_panel_feature_plus_te_official_hardened_all_labeled_d4__seed42__screen",
    "KANSER": "mcc_pah_recall_safe_friend_d5__seed13__specialist",
    "CFTR": "hidden_anchor_scoremax_balanced_d5_precision_guarded__seed13__final",
}
THRESHOLDS = np.round(np.arange(0.05, 0.9501, 0.005), 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Robust panel member selector.")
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


def parse_seed(model_id: str) -> int | None:
    match = re.search(r"__seed(\d+)", str(model_id))
    return int(match.group(1)) if match else None


def load_prediction_rows() -> pd.DataFrame:
    usecols = ["model_id", "candidate", "dataset", "split_name", "row_key", "label", "score"]
    frames = []
    for path in PREDICTION_POOLS:
        if not path.exists():
            continue
        frame = pd.read_csv(path, usecols=lambda col: col in usecols)
        frame["source_pool"] = str(path)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No prediction pools found.")
    out = pd.concat(frames, ignore_index=True, sort=False)
    out["label"] = pd.to_numeric(out["label"]).astype(int)
    out["score"] = pd.to_numeric(out["score"])
    return out


def vectorized_best(y: np.ndarray, score: np.ndarray, panel: str) -> dict[str, Any]:
    y = y.astype(int)
    score = score.astype(float)
    pred = score[:, None] >= THRESHOLDS[None, :]
    pos = y == 1
    neg = ~pos
    tp = (pred & pos[:, None]).sum(axis=0).astype(float)
    fp = (pred & neg[:, None]).sum(axis=0).astype(float)
    fn = ((~pred) & pos[:, None]).sum(axis=0).astype(float)
    tn = ((~pred) & neg[:, None]).sum(axis=0).astype(float)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    specificity = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denom, out=np.zeros_like(tp), where=denom > 0)
    objective = 0.42 * mcc + 0.28 * f1 + 0.12 * precision + 0.10 * specificity + 0.08 * recall

    guard = np.ones_like(objective, dtype=bool)
    if panel == "MASTER":
        guard &= precision >= 0.55
        guard &= mcc >= 0.50
    elif panel == "PAH":
        guard &= recall >= 0.90
        guard &= f1 >= 0.80
    elif panel == "KANSER":
        guard &= f1 >= 0.80
    elif panel == "CFTR":
        guard &= f1 >= 0.85
    eligible_idx = np.flatnonzero(guard)
    if len(eligible_idx) == 0:
        eligible_idx = np.arange(len(THRESHOLDS))
        guard_pass = False
    else:
        guard_pass = True
    order_values = np.lexsort(
        (
            precision[eligible_idx],
            f1[eligible_idx],
            mcc[eligible_idx],
            objective[eligible_idx],
        )
    )
    idx = eligible_idx[order_values[-1]]
    return {
        "threshold": float(THRESHOLDS[idx]),
        "rows": int(len(y)),
        "label_0": int((y == 0).sum()),
        "label_1": int((y == 1).sum()),
        "tn": int(tn[idx]),
        "fp": int(fp[idx]),
        "fn": int(fn[idx]),
        "tp": int(tp[idx]),
        "precision": float(precision[idx]),
        "recall": float(recall[idx]),
        "specificity": float(specificity[idx]),
        "f1": float(f1[idx]),
        "mcc": float(mcc[idx]),
        "objective": float(objective[idx]),
        "guardrail_pass": bool(guard_pass),
    }


def panel_scoreboard(rows: pd.DataFrame, artifacts: dict[tuple[str, int], dict[str, str]], panel: str) -> pd.DataFrame:
    split = PANEL_SPLITS[panel]
    sub = rows[(rows["dataset"].astype(str) == panel) & (rows["split_name"].astype(str) == split)].copy()
    dedup = (
        sub.groupby(["model_id", "row_key"], as_index=False)
        .agg(candidate=("candidate", "first"), label=("label", "first"), score=("score", "mean"))
    )
    counts = dedup["model_id"].value_counts()
    model_ids = counts[counts >= MIN_ROWS[panel]].index.tolist()
    out_rows = []
    for model_id in model_ids:
        group = dedup[dedup["model_id"] == model_id]
        metrics = vectorized_best(group["label"].to_numpy(), group["score"].to_numpy(), panel)
        candidate = str(group["candidate"].iloc[0])
        seed = parse_seed(str(model_id))
        artifact = artifacts.get((candidate, seed or -1), {})
        out_rows.append(
            {
                "panel": panel,
                "split_name": split,
                "model_id": str(model_id),
                "candidate": candidate,
                "seed": seed,
                **metrics,
                "artifact_ready": bool(artifact.get("model_path") and artifact.get("schema_path")),
                "model_path": artifact.get("model_path", ""),
                "schema_path": artifact.get("schema_path", ""),
                "is_current": str(model_id) == CURRENT_MODEL_IDS[panel],
            }
        )
    return pd.DataFrame(out_rows).sort_values(
        ["guardrail_pass", "artifact_ready", "objective", "mcc", "f1", "precision"],
        ascending=False,
    )


def select_panel_rows(scoreboard: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    deployable = scoreboard[scoreboard["artifact_ready"]].copy()
    if deployable.empty:
        raise ValueError(f"No deployable candidates for {scoreboard['panel'].iloc[0]}")
    best = deployable.iloc[0]
    current_rows = scoreboard[scoreboard["is_current"]]
    current = current_rows.iloc[0] if not current_rows.empty else best
    return best, current


def summarize(rows: pd.DataFrame, policy: str) -> dict[str, Any]:
    out: dict[str, Any] = {"policy": policy, "panel_count": int(len(rows))}
    for metric in ["f1", "mcc", "precision", "recall", "specificity"]:
        out[f"macro_{metric}"] = float(rows[metric].mean())
        out[f"min_panel_{metric}"] = float(rows[metric].min())
    out["macro_objective"] = float(rows["objective"].mean())
    out["all_guardrails_pass"] = bool(rows["guardrail_pass"].all())
    return out


def build_manifest(base_manifest_path: Path, selected: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    base = json.loads(base_manifest_path.read_text(encoding="utf-8"))

    def member(row: pd.Series) -> dict[str, Any]:
        return {
            "candidate": str(row["candidate"]),
            "seed": int(row["seed"]) if pd.notna(row["seed"]) else 0,
            "model_id": str(row["model_id"]),
            "model_path": str(row["model_path"]),
            "schema_path": str(row["schema_path"]),
            "weight": 1.0,
            "selection_rank": 1,
        }

    by_panel = {str(row["panel"]): row for _, row in selected.iterrows()}
    manifest = dict(base)
    manifest["selection_summary"] = {
        "selected_candidate": "robust_panel_model_selector",
        "selected_model_type": "PanelRouterSingleMemberEnsembles",
        "selection_reason": "best guardrailed deployable member per panel from all current validation pools",
        "package_mode": "MASTER global fallback plus panel-specific one-member ensembles",
        "source_manifest": str(base_manifest_path),
        "member_count": int(len(by_panel)),
    }
    manifest["global_ensemble"] = {"mode": "average", "members": [member(by_panel["MASTER"])]}
    manifest["panel_ensembles"] = {
        panel: {"mode": "average", "members": [member(by_panel[panel])]}
        for panel in ["KANSER", "PAH", "CFTR"]
        if panel in by_panel
    }
    thresholds = {panel: float(row["threshold"]) for panel, row in by_panel.items()}
    manifest["threshold_policy"] = {
        "primary_threshold": float(thresholds["MASTER"]),
        "global_threshold": float(thresholds["MASTER"]),
        "mcc_threshold": float(thresholds["MASTER"]),
        "panel_thresholds": thresholds,
        "threshold_source": "panel_robust_model_selector",
    }
    path = output_dir / "manifests" / "robust_panel_model_router_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def write_report(output_dir: Path, selected: pd.DataFrame, current: pd.DataFrame, comparison: pd.DataFrame) -> None:
    lines = [
        "# Panel Robust Model Selector",
        "",
        "Bu kosu yeni model egitmez; mevcut prediction pool ve deploy edilebilir artifact'ler icinden panel bazli en iyi tekil model + threshold adayini secer.",
        "",
        "## Before / After",
        "",
        "| Metric | Current router | Robust selector | Delta |",
        "|---|---:|---:|---:|",
    ]
    for _, row in comparison.iterrows():
        lines.append(f"| {row['metric']} | {row['current']:.4f} | {row['selected']:.4f} | {row['delta']:+.4f} |")
    lines.extend(["", "## Selected Panels", "", "| Panel | Selected model | Threshold | F1 | MCC | Precision | Recall | Specificity | Current? |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for _, row in selected.iterrows():
        lines.append(
            f"| {row['panel']} | `{row['model_id']}` | {row['threshold']:.3f} | {row['f1']:.4f} | {row['mcc']:.4f} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {row['specificity']:.4f} | `{bool(row['is_current'])}` |"
        )
    lines.extend(["", "## Decision", ""])
    if float(comparison.loc[comparison["metric"] == "macro_mcc", "delta"].iloc[0]) > 0 and bool(selected["guardrail_pass"].all()):
        lines.append("Robust selector deployable bir challenger manifest uretmistir; hidden-test varsayimina gore mevcut router ile birlikte degerlendirilmelidir.")
    else:
        lines.append("Robust selector mevcut router'i anlamli sekilde gecmedigi icin diagnostic kalir.")
    (output_dir / "reports" / "panel_robust_model_selector_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    ensure_dirs(output_dir)
    rows = load_prediction_rows()
    artifacts = scan_model_artifacts(ARTIFACT_ROOTS)

    scoreboards = []
    selected_rows = []
    current_rows = []
    for panel in PANELS:
        scoreboard = panel_scoreboard(rows, artifacts, panel)
        scoreboards.append(scoreboard)
        best, current = select_panel_rows(scoreboard)
        selected_rows.append(best)
        current_rows.append(current)
    all_scoreboard = pd.concat(scoreboards, ignore_index=True)
    selected = pd.DataFrame(selected_rows)
    current = pd.DataFrame(current_rows)
    current_summary = summarize(current, "current_router_members")
    selected_summary = summarize(selected, "robust_selected_members")
    comparison = pd.DataFrame(
        [
            {
                "metric": metric,
                "current": current_summary[metric],
                "selected": selected_summary[metric],
                "delta": selected_summary[metric] - current_summary[metric],
            }
            for metric in ["macro_f1", "macro_mcc", "macro_precision", "macro_recall", "macro_specificity", "macro_objective"]
        ]
    )
    metrics_dir = output_dir / "metrics"
    all_scoreboard.to_csv(metrics_dir / "panel_model_scoreboard.csv", index=False)
    all_scoreboard.groupby("panel", group_keys=False).head(20).to_csv(metrics_dir / "panel_top20_scoreboard.csv", index=False)
    selected.to_csv(metrics_dir / "selected_panel_models.csv", index=False)
    current.to_csv(metrics_dir / "current_panel_models.csv", index=False)
    pd.DataFrame([current_summary, selected_summary]).to_csv(metrics_dir / "panel_model_router_summary.csv", index=False)
    comparison.to_csv(metrics_dir / "panel_model_before_after.csv", index=False)
    manifest = build_manifest(args.base_manifest.resolve(), selected, output_dir)
    write_report(output_dir, selected, current, comparison)

    print("Panel robust model selector complete")
    print(comparison.to_string(index=False))
    print("Selected:")
    print(selected[["panel", "model_id", "threshold", "f1", "mcc", "precision", "recall", "specificity", "guardrail_pass", "artifact_ready", "is_current"]].to_string(index=False))
    print("Manifest:", output_dir / "manifests" / "robust_panel_model_router_manifest.json")
    print("Thresholds:", manifest["threshold_policy"]["panel_thresholds"])


if __name__ == "__main__":
    main()
