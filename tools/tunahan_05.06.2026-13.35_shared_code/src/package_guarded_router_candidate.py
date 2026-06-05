#!/usr/bin/env python3
"""Package and smoke-test the guarded panel-router candidate."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "guarded_router_final_candidate"
BASE_ROUTER_MANIFEST = (
    ROOT
    / "outputs"
    / "panel_router_score_optimizer_with_exports"
    / "manifests"
    / "predict_teknofest_panel_router_manifest.json"
)
GUARD_MANIFEST = ROOT / "outputs" / "router_signature_guard_probe" / "manifests" / "master_signature_guard_manifest.json"
DATA_DIR = ROOT / "EĞİTİM (TRAIN) SETLERİ"
PANELS = ("MASTER", "KANSER", "PAH", "CFTR")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package guarded router final candidate.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-router-manifest", type=Path, default=BASE_ROUTER_MANIFEST)
    parser.add_argument("--guard-manifest", type=Path, default=GUARD_MANIFEST)
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "metrics": output_dir / "metrics",
        "manifests": output_dir / "manifests",
        "predictions": output_dir / "predictions",
        "reports": output_dir / "reports",
        "scripts": output_dir / "scripts",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def input_csv(panel: str) -> Path:
    path = DATA_DIR / f"YARISMA_TRAIN_{panel}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def run_prediction(panel: str, output_path: Path, base_manifest: Path, guard_manifest: Path) -> None:
    cmd = [
        sys.executable,
        str(ROOT / "src" / "predict_teknofest.py"),
        str(input_csv(panel)),
        "--model-mode",
        "ensemble",
        "--ensemble-manifest",
        str(base_manifest),
        "--panel",
        panel,
        "--threshold-mode",
        "panel",
        "--guard-manifest",
        str(guard_manifest),
        "--output",
        str(output_path),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)


def specificity(y: pd.Series, pred: pd.Series) -> float:
    neg = y.astype(int) == 0
    if not neg.any():
        return 0.0
    return float((pred[neg].astype(int) == 0).mean())


def metric_row(panel: str, path: Path) -> dict[str, Any]:
    df = pd.read_csv(path)
    y = pd.to_numeric(df["Label"], errors="coerce").astype(int)
    pred = pd.to_numeric(df["prediction"], errors="coerce").astype(int)
    row = {
        "panel": panel,
        "rows": int(len(df)),
        "label_0": int((y == 0).sum()),
        "label_1": int((y == 1).sum()),
        "prediction_positive": int(pred.sum()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": specificity(y, pred),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "guard_applied": bool(df.get("guard_applied", pd.Series([False])).astype(bool).any()),
        "guard_name": str(df.get("guard_name", pd.Series([""])).iloc[0]) if "guard_name" in df.columns else "",
        "prediction_path": str(path),
    }
    if "prediction_before_guard" in df.columns:
        before = pd.to_numeric(df["prediction_before_guard"], errors="coerce").fillna(pred).astype(int)
        row["prediction_positive_before_guard"] = int(before.sum())
        row["guard_flips_to_benign"] = int(((before == 1) & (pred == 0)).sum())
        row["f1_before_guard"] = float(f1_score(y, before, zero_division=0))
        row["mcc_before_guard"] = float(matthews_corrcoef(y, before))
    else:
        row["prediction_positive_before_guard"] = int(pred.sum())
        row["guard_flips_to_benign"] = 0
        row["f1_before_guard"] = row["f1"]
        row["mcc_before_guard"] = row["mcc"]
    return row


def load_optional_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def write_manifest(output_dir: Path, dirs: dict[str, Path], base_manifest: Path, guard_manifest: Path, smoke_metrics: pd.DataFrame) -> Path:
    manifest = {
        "name": "guarded_panel_router_master_signature_guard",
        "base_router_manifest": str(base_manifest),
        "guard_manifest": str(guard_manifest),
        "prediction_script": str(ROOT / "src" / "predict_teknofest.py"),
        "usage": {
            "model_mode": "ensemble",
            "threshold_mode": "panel",
            "guard_manifest_argument": str(guard_manifest),
        },
        "panels": list(PANELS),
        "decision_priority": "F1 first, MCC second; guard accepted only because multi-seed F1 and MCC both improved for MASTER.",
        "smoke_metrics_path": str(dirs["metrics"] / "guarded_router_smoke_metrics.csv"),
        "smoke_macro": {
            "macro_f1": float(smoke_metrics["f1"].mean()),
            "macro_mcc": float(smoke_metrics["mcc"].mean()),
            "macro_precision": float(smoke_metrics["precision"].mean()),
            "macro_recall": float(smoke_metrics["recall"].mean()),
        },
    }
    path = dirs["manifests"] / "guarded_router_final_candidate_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "No rows."
    show = df.copy()
    for col in show.columns:
        if pd.api.types.is_float_dtype(show[col]):
            show[col] = show[col].map(lambda value: f"{float(value):.4f}")
    lines = ["| " + " | ".join(show.columns) + " |", "| " + " | ".join(["---"] * len(show.columns)) + " |"]
    for row in show.astype(str).values.tolist():
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_report(dirs: dict[str, Path], smoke_metrics: pd.DataFrame, manifest_path: Path) -> None:
    multiseed = load_optional_csv(ROOT / "outputs" / "router_signature_guard_multiseed" / "metrics" / "guard_stability_summary.csv")
    before_after = load_optional_csv(ROOT / "outputs" / "router_signature_guard_probe" / "metrics" / "guarded_router_before_after.csv")
    cols = [
        "panel",
        "f1",
        "mcc",
        "precision",
        "recall",
        "specificity",
        "guard_applied",
        "guard_flips_to_benign",
        "f1_before_guard",
        "mcc_before_guard",
    ]
    lines = [
        "# Guarded Router Final Candidate",
        "",
        "This package is a deploy smoke candidate, not an official hidden-test result.",
        "",
        f"Manifest: `{manifest_path}`",
        "",
        "## Smoke Metrics On Local Labelled CSVs",
        "",
        markdown_table(smoke_metrics[cols]),
        "",
        "## Multi-Seed MASTER Guard Validation",
        "",
        markdown_table(multiseed.head(6)),
        "",
        "## Official-Like Before/After",
        "",
        markdown_table(before_after[before_after["scenario"].astype(str).str.contains("current_router|master_extratrees", regex=True)].head(12) if not before_after.empty else before_after),
    ]
    (dirs["reports"] / "guarded_router_final_candidate_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(args.output_dir)
    rows = []
    for panel in PANELS:
        output_path = dirs["predictions"] / f"{panel.lower()}_guarded_router_smoke.csv"
        run_prediction(panel, output_path, args.base_router_manifest, args.guard_manifest)
        rows.append(metric_row(panel, output_path))
    smoke_metrics = pd.DataFrame(rows)
    smoke_metrics.to_csv(dirs["metrics"] / "guarded_router_smoke_metrics.csv", index=False)
    manifest_path = write_manifest(args.output_dir, dirs, args.base_router_manifest, args.guard_manifest, smoke_metrics)
    write_report(dirs, smoke_metrics, manifest_path)
    script_target = dirs["scripts"] / "package_guarded_router_candidate.py"
    script_target.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    main()
