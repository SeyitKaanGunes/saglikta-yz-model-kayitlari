#!/usr/bin/env python3
"""Package the combined MASTER guard + PAH F1/MCC blend router candidate."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "master_guard_pah_blend_final_candidate"
SOURCE_ROUTER_DIR = ROOT / "outputs" / "pah_f1_mcc_blend_probe_fast"
SOURCE_ROUTER_MANIFEST = SOURCE_ROUTER_DIR / "manifests" / "pah_f1_mcc_blend_router_manifest_portable.json"
SOURCE_GUARD_MANIFEST = ROOT / "outputs" / "router_signature_guard_probe" / "manifests" / "master_signature_guard_manifest.json"
SOURCE_GUARD_MODEL = ROOT / "outputs" / "router_signature_guard_probe" / "models" / "master_extratrees_signature_guard.joblib"
PYTHON = ROOT / ".venv" / "bin" / "python"
PREDICT_SCRIPT = ROOT / "src" / "predict_teknofest.py"
TRAIN_DIR = ROOT / "EĞİTİM (TRAIN) SETLERİ"
PANELS = ("MASTER", "KANSER", "PAH", "CFTR")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package combined MASTER guard + PAH blend candidate.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "manifests": output_dir / "manifests",
        "models": output_dir / "models",
        "schemas": output_dir / "schemas",
        "guards": output_dir / "guards",
        "metrics": output_dir / "metrics",
        "predictions": output_dir / "predictions",
        "reports": output_dir / "reports",
        "scripts": output_dir / "scripts",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def copy_router_artifacts(source_dir: Path, output_dir: Path) -> Path:
    for subdir in ("models", "schemas"):
        dst = output_dir / subdir
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(source_dir / subdir, dst)
    manifest = load_json(SOURCE_ROUTER_MANIFEST)
    manifest["base_dir"] = ".."
    manifest["selection_summary"] = {
        **manifest.get("selection_summary", {}),
        "combined_candidate": "MASTER ExtraTrees guard + PAH F1/MCC rank blend",
    }
    out_path = output_dir / "manifests" / "combined_router_manifest.json"
    write_json(out_path, manifest)
    return out_path


def build_guard_manifest(output_dir: Path) -> Path:
    shutil.copy2(SOURCE_GUARD_MODEL, output_dir / "guards" / SOURCE_GUARD_MODEL.name)
    original = load_json(SOURCE_GUARD_MANIFEST)
    guards = [
        guard
        for guard in original.get("guards", [])
        if guard.get("panel") == "MASTER" and "extratrees" in str(guard.get("guard_name", "")).lower()
    ]
    if not guards:
        raise ValueError("Could not find MASTER ExtraTrees guard in source manifest.")
    guard = dict(guards[0])
    guard["model_path"] = f"../guards/{SOURCE_GUARD_MODEL.name}"
    guard["packaged_from"] = str(SOURCE_GUARD_MANIFEST)
    manifest = {
        "guards": [guard],
        "selection_summary": {
            "candidate": "master_extratrees_signature_guard",
            "action": "positive_predictions_can_flip_to_0_only",
            "source_manifest": str(SOURCE_GUARD_MANIFEST),
        },
    }
    out_path = output_dir / "manifests" / "master_extratrees_guard_manifest.json"
    write_json(out_path, manifest)
    return out_path


def run_prediction(input_csv: Path, output_csv: Path, panel: str, router_manifest: Path, guard_manifest: Path) -> None:
    cmd = [
        str(PYTHON),
        str(PREDICT_SCRIPT),
        str(input_csv),
        "--output",
        str(output_csv),
        "--model-mode",
        "ensemble",
        "--ensemble-manifest",
        str(router_manifest),
        "--panel",
        panel,
        "--threshold-mode",
        "panel",
        "--guard-manifest",
        str(guard_manifest),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)


def smoke_metrics(prediction_csv: Path, train_csv: Path, panel: str) -> dict[str, Any]:
    pred = pd.read_csv(prediction_csv)
    train = pd.read_csv(train_csv)
    merged = pred.merge(
        train[["Variant_ID", "Label"]].rename(columns={"Label": "true_label"}),
        on="Variant_ID",
        how="left",
    )
    y = merged["true_label"].astype(int).to_numpy()
    p = merged["prediction"].astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    row = {
        "panel": panel,
        "rows": int(len(merged)),
        "threshold": float(merged["threshold_used"].iloc[0]),
        "f1": float(f1_score(y, p, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, p)),
        "precision": float(precision_score(y, p, zero_division=0)),
        "recall": float(recall_score(y, p, zero_division=0)),
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "prediction_positive": int(p.sum()),
        "ensemble_mode": str(merged.get("ensemble_mode", pd.Series([""])).iloc[0]),
        "member_count": int(merged.get("member_count", pd.Series([0])).iloc[0]),
        "guard_applied": bool(merged.get("guard_applied", pd.Series([False])).astype(bool).any()),
    }
    if "prediction_before_guard" in merged:
        before = merged["prediction_before_guard"].astype(int).to_numpy()
        row["guard_flips_to_benign"] = int(((before == 1) & (p == 0)).sum())
        row["f1_before_guard"] = float(f1_score(y, before, zero_division=0))
        row["mcc_before_guard"] = float(matthews_corrcoef(y, before))
    return row


def write_docs(output_dir: Path) -> None:
    projection = pd.read_csv(SOURCE_ROUTER_DIR / "metrics" / "combined_candidate_projection.csv")
    decision = pd.read_csv(SOURCE_ROUTER_DIR / "metrics" / "pah_blend_decision_table.csv")
    projection.to_csv(output_dir / "metrics" / "combined_candidate_projection.csv", index=False)
    decision.to_csv(output_dir / "metrics" / "pah_blend_decision_table.csv", index=False)
    projection_text = projection.to_string(index=False)
    decision_text = decision.to_string(index=False)
    readme = f"""# MASTER Guard + PAH F1-MCC Blend Final Candidate

Owner: Tunahan / Codex

Purpose: package the strongest current F1-first, MCC-uplift deployable challenger as one runnable artifact.

## Components

- Router: deployable panel router with PAH two-member rank-average blend.
- MASTER guard: ExtraTrees signature guard that can only flip selected positive MASTER predictions to benign.
- KANSER/CFTR: unchanged best deployable router members.

## Local Validation Projection

```text
{projection_text}
```

## PAH Blend Decision

```text
{decision_text}
```

## How To Predict

Use `predict_teknofest.py` with both manifests:

```bash
python src/predict_teknofest.py INPUT.csv \\
  --model-mode ensemble \\
  --ensemble-manifest manifests/combined_router_manifest.json \\
  --guard-manifest manifests/master_extratrees_guard_manifest.json \\
  --panel auto \\
  --threshold-mode panel \\
  --output predictions.csv
```

The package is portable inside this folder: models, schemas, and guard model are included.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    preprocessing = """# Preprocessing

No new preprocessing is introduced in this packaging step.

Each CatBoost member uses its own stored schema and the existing `predict_teknofest.py` preprocessing logic:

- missing values and missing flags according to each schema,
- aggregate/friend features according to each schema,
- optional target encoding mappings stored in each schema,
- rank-average routing for PAH,
- positive-to-benign-only ExtraTrees guard for MASTER.

`Variant_ID` and `Label` are not model features.
"""
    (output_dir / "preprocessing.md").write_text(preprocessing, encoding="utf-8")
    params = {
        "owner": "Tunahan / Codex",
        "candidate": "master_guard_plus_pah_f1_mcc_blend",
        "router_manifest": "manifests/combined_router_manifest.json",
        "guard_manifest": "manifests/master_extratrees_guard_manifest.json",
        "selection_priority": "F1 first, MCC uplift second",
        "master_guard": "ExtraTrees positive-to-benign guard",
        "pah_ensemble_mode": "rank_average",
        "pah_threshold": 0.31,
    }
    write_json(output_dir / "params.json", params)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    dirs = ensure_dirs(output_dir)
    router_manifest = copy_router_artifacts(SOURCE_ROUTER_DIR, output_dir)
    guard_manifest = build_guard_manifest(output_dir)
    shutil.copy2(PREDICT_SCRIPT, dirs["scripts"] / "predict_teknofest.py")
    shutil.copy2(Path(__file__), dirs["scripts"] / Path(__file__).name)
    write_docs(output_dir)

    metric_rows = []
    for panel in PANELS:
        train_csv = TRAIN_DIR / f"YARISMA_TRAIN_{panel}.csv"
        prediction_csv = dirs["predictions"] / f"{panel.lower()}_combined_candidate_smoke.csv"
        run_prediction(train_csv, prediction_csv, panel, router_manifest, guard_manifest)
        metric_rows.append(smoke_metrics(prediction_csv, train_csv, panel))
    pd.DataFrame(metric_rows).to_csv(dirs["metrics"] / "combined_candidate_smoke_metrics.csv", index=False)


if __name__ == "__main__":
    main()
