#!/usr/bin/env python3
"""PAH F1-first MCC blend probe for deployable router members.

This probe uses the existing validation prediction pool only for scoring. It
only promotes blends whose member models have a real model/schema artifact that
`predict_teknofest.py` can load.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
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
DEFAULT_OUTPUT = ROOT / "outputs" / "pah_f1_mcc_blend_probe"
PREDICTION_POOL = ROOT / "outputs" / "master_pah_mcc_beast_run" / "predictions" / "combined_validation_prediction_pool.csv"
ROUTER_TABLE = (
    ROOT
    / "outputs"
    / "panel_router_score_optimizer_with_exports"
    / "metrics"
    / "deployable_panel_router_best_table.csv"
)
BASE_ROUTER_MANIFEST = (
    ROOT
    / "outputs"
    / "panel_router_score_optimizer_with_exports"
    / "manifests"
    / "predict_teknofest_panel_router_manifest.json"
)
THRESHOLDS = np.round(np.linspace(0.02, 0.98, 193), 4)
BASE_PAH_MODEL_ID = "hidden_random_31_panel_feature_plus_te_official_hardened_all_labeled_d4__seed42__screen"
MIN_PAH_RECALL = 0.90


@dataclass(frozen=True)
class Artifact:
    model_id: str
    candidate: str
    seed: int | None
    model_path: Path
    schema_path: Path
    manifest_path: Path
    scope: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe deployable PAH blends with F1-first MCC selection.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prediction-pool", type=Path, default=PREDICTION_POOL)
    parser.add_argument("--router-manifest", type=Path, default=BASE_ROUTER_MANIFEST)
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "metrics": output_dir / "metrics",
        "manifests": output_dir / "manifests",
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


def resolve_path(base_dir: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "rows": int(len(y_true)),
        "label_0": int((y_true == 0).sum()),
        "label_1": int((y_true == 1).sum()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "predicted_positive_rate": float(pred.mean()),
    }


def select_f1_first_threshold(y_true: np.ndarray, score: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    pred = s[:, None] >= THRESHOLDS[None, :]
    pos = y[:, None] == 1
    neg = ~pos
    tp = (pred & pos).sum(axis=0).astype(float)
    fp = (pred & neg).sum(axis=0).astype(float)
    fn = ((~pred) & pos).sum(axis=0).astype(float)
    tn = ((~pred) & neg).sum(axis=0).astype(float)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    specificity = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denom, out=np.zeros_like(tp), where=denom > 0)
    accuracy = np.divide(tp + tn, len(y), out=np.zeros_like(tp), where=len(y) > 0)
    balanced_accuracy = (recall + specificity) / 2.0
    predicted_positive_rate = np.asarray(pred.mean(axis=0), dtype=float)
    mask = recall >= MIN_PAH_RECALL
    if not mask.any():
        mask = np.ones_like(recall, dtype=bool)
    # F1 is primary; MCC and precision only break close F1 ties.
    order_frame = pd.DataFrame(
        {
            "idx": np.arange(len(THRESHOLDS)),
            "f1": np.where(mask, f1, -1.0),
            "mcc": np.where(mask, mcc, -1.0),
            "precision": np.where(mask, precision, -1.0),
        }
    )
    idx = int(order_frame.sort_values(["f1", "mcc", "precision"], ascending=False).iloc[0]["idx"])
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
        "accuracy": float(accuracy[idx]),
        "balanced_accuracy": float(balanced_accuracy[idx]),
        "predicted_positive_rate": float(predicted_positive_rate[idx]),
        "threshold_objective": float(f1[idx] + 0.25 * mcc[idx] + 0.03 * precision[idx]),
    }


def rank_average(scores: list[np.ndarray], weights: list[float]) -> np.ndarray:
    ranks = [pd.Series(score).rank(method="average", pct=True).to_numpy() for score in scores]
    return np.average(np.vstack(ranks), axis=0, weights=np.asarray(weights, dtype=float))


def probability_average(scores: list[np.ndarray], weights: list[float]) -> np.ndarray:
    return np.average(np.vstack(scores), axis=0, weights=np.asarray(weights, dtype=float))


def possible_model_ids(member: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    if member.get("model_id"):
        ids.append(str(member["model_id"]))
    candidate = member.get("candidate")
    seed = member.get("seed")
    if candidate is not None and seed is not None:
        for stage in ("final", "screen", "specialist"):
            ids.append(f"{candidate}__seed{seed}__{stage}")
    return list(dict.fromkeys(ids))


def manifest_base_dir(manifest_path: Path, manifest: dict[str, Any]) -> Path:
    raw = manifest.get("base_dir")
    if raw is None:
        return manifest_path.parent
    path = Path(raw)
    return path if path.is_absolute() else manifest_path.parent / path


def iter_manifest_members(manifest_path: Path) -> list[tuple[str, dict[str, Any], Path]]:
    if not manifest_path.exists():
        return []
    manifest = load_json(manifest_path)
    base_dir = manifest_base_dir(manifest_path, manifest)
    ensembles: list[tuple[str, dict[str, Any]]] = []
    if isinstance(manifest.get("global_ensemble"), dict):
        ensembles.append(("global_ensemble", manifest["global_ensemble"]))
    for panel, ensemble in manifest.get("panel_ensembles", {}).items():
        if isinstance(ensemble, dict):
            ensembles.append((f"{panel}_panel_ensemble", ensemble))
    members = []
    for scope, ensemble in ensembles:
        for member in ensemble.get("members", []):
            members.append((scope, member, base_dir))
    return members


def build_artifact_map() -> dict[str, Artifact]:
    manifest_paths = [
        BASE_ROUTER_MANIFEST,
        ROOT / "outputs" / "score_max" / "ensemble_manifest.json",
        ROOT / "outputs" / "hidden_test_strategy" / "night_run" / "ensemble_manifest.json",
        ROOT / "outputs" / "unified_score_lab" / "experiments" / "night_run_final" / "ensemble_manifest.json",
        ROOT / "outputs" / "integrated_tactical_night_run" / "night_run" / "manifests" / "best_integrated_ensemble.json",
        ROOT / "outputs" / "tactical_score_sprint" / "manifests" / "finalist_manifest.json",
        ROOT / "outputs" / "f1_mcc_prior_search" / "manifests" / "final_f1_mcc_router_manifest.json",
    ]
    artifacts: dict[str, Artifact] = {}
    for manifest_path in manifest_paths:
        for scope, member, base_dir in iter_manifest_members(manifest_path):
            model_path = resolve_path(base_dir, member.get("model_path"))
            schema_path = resolve_path(base_dir, member.get("schema_path"))
            if model_path is None or schema_path is None:
                continue
            if not model_path.exists() or not schema_path.exists():
                continue
            candidate = str(member.get("candidate", model_path.stem))
            seed = member.get("seed")
            seed_int = int(seed) if seed is not None else None
            for model_id in possible_model_ids(member):
                artifacts.setdefault(
                    model_id,
                    Artifact(
                        model_id=model_id,
                        candidate=candidate,
                        seed=seed_int,
                        model_path=model_path,
                        schema_path=schema_path,
                        manifest_path=manifest_path,
                        scope=scope,
                    ),
                )
    return artifacts


def load_pah_pool(path: Path) -> dict[str, pd.DataFrame]:
    pool = pd.read_csv(path)
    pool = pool[(pool["dataset"] == "PAH") & (pool["split_name"] == "panel_no_overlap")].copy()
    out: dict[str, pd.DataFrame] = {}
    for model_id, group in pool.groupby("model_id", sort=False):
        clean = (
            group[["Variant_ID", "label", "score"]]
            .assign(Variant_ID=lambda x: x["Variant_ID"].astype(str), label=lambda x: x["label"].astype(int))
            .groupby("Variant_ID", as_index=False)
            .agg(label=("label", "first"), score=("score", "mean"))
            .sort_values("Variant_ID")
            .reset_index(drop=True)
        )
        out[str(model_id)] = clean
    return out


def evaluate_single_models(predictions: dict[str, pd.DataFrame], artifacts: dict[str, Artifact]) -> pd.DataFrame:
    rows = []
    for model_id, pred_df in predictions.items():
        y = pred_df["label"].to_numpy(dtype=int)
        score = pred_df["score"].to_numpy(dtype=float)
        row = select_f1_first_threshold(y, score)
        row.update(
            {
                "model_id": model_id,
                "candidate": model_id.split("__seed")[0],
                "artifact_ready": model_id in artifacts,
                "mode": "single",
                "base_weight": 1.0,
                "partner_model_id": "",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["artifact_ready", "f1", "mcc"], ascending=[False, False, False])


def evaluate_pair_blends(
    predictions: dict[str, pd.DataFrame],
    artifacts: dict[str, Artifact],
    base_model_id: str,
    base_metrics: dict[str, Any],
) -> pd.DataFrame:
    base_df = predictions[base_model_id]
    y = base_df["label"].to_numpy(dtype=int)
    base_score = base_df["score"].to_numpy(dtype=float)
    base_variants = base_df["Variant_ID"].tolist()
    rows = []
    for partner_id, partner_df in predictions.items():
        if partner_id == base_model_id or partner_id not in artifacts:
            continue
        aligned = base_df[["Variant_ID", "label", "score"]].merge(
            partner_df[["Variant_ID", "score"]],
            on="Variant_ID",
            how="inner",
            suffixes=("_base", "_partner"),
        )
        if len(aligned) != len(base_variants):
            continue
        aligned = aligned.sort_values("Variant_ID")
        if not np.array_equal(aligned["label"].to_numpy(dtype=int), y):
            continue
        partner_score = aligned["score_partner"].to_numpy(dtype=float)
        for mode in ("rank_average", "average"):
            for base_weight in (0.25, 0.35, 0.50, 0.65, 0.75):
                weights = [base_weight, 1.0 - base_weight]
                if mode == "rank_average":
                    blended = rank_average([base_score, partner_score], weights)
                else:
                    blended = probability_average([base_score, partner_score], weights)
                row = select_f1_first_threshold(y, blended)
                row.update(
                    {
                        "model_id": f"pah_{mode}_blend",
                        "candidate": f"{base_model_id} + {partner_id}",
                        "artifact_ready": True,
                        "mode": mode,
                        "base_model_id": base_model_id,
                        "partner_model_id": partner_id,
                        "base_weight": base_weight,
                        "partner_weight": 1.0 - base_weight,
                        "f1_delta_vs_base": row["f1"] - base_metrics["f1"],
                        "mcc_delta_vs_base": row["mcc"] - base_metrics["mcc"],
                        "precision_delta_vs_base": row["precision"] - base_metrics["precision"],
                        "recall_delta_vs_base": row["recall"] - base_metrics["recall"],
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows).sort_values(["f1", "mcc", "precision"], ascending=False)


def current_pah_router_member(manifest: dict[str, Any]) -> dict[str, Any]:
    panel = manifest.get("panel_ensembles", {}).get("PAH", {})
    members = panel.get("members", [])
    if not members:
        raise ValueError("Base router manifest has no PAH member.")
    return dict(members[0])


def make_candidate_manifest(
    base_manifest_path: Path,
    best_row: pd.Series,
    artifacts: dict[str, Artifact],
    output_path: Path,
) -> dict[str, Any]:
    manifest = load_json(base_manifest_path)
    partner = artifacts[str(best_row["partner_model_id"])]
    pah_member = current_pah_router_member(manifest)
    pah_member["weight"] = float(best_row["base_weight"])
    partner_member = {
        "candidate": partner.candidate,
        "seed": partner.seed,
        "model_id": partner.model_id,
        "model_path": str(partner.model_path),
        "schema_path": str(partner.schema_path),
        "weight": float(best_row["partner_weight"]),
        "selection_rank": 2,
        "source_manifest": str(partner.manifest_path),
    }
    manifest["selection_summary"] = {
        **manifest.get("selection_summary", {}),
        "pah_blend_probe": "PAH rank/probability blend selected with F1-first MCC objective.",
        "pah_blend_partner": str(best_row["partner_model_id"]),
    }
    manifest.setdefault("panel_ensembles", {})["PAH"] = {
        "mode": str(best_row["mode"]),
        "members": [pah_member, partner_member],
    }
    policy = manifest.setdefault("threshold_policy", {})
    policy.setdefault("panel_thresholds", {})["PAH"] = float(best_row["threshold"])
    policy["threshold_source"] = "PAH panel_no_overlap F1-first MCC blend probe"
    write_json(output_path, manifest)
    return manifest


def write_report(path: Path, base_row: dict[str, Any], best_row: pd.Series | None) -> None:
    lines = [
        "# PAH F1-MCC Blend Probe",
        "",
        "This is a deployability-filtered probe: only blends with real model/schema artifacts are allowed as finalists.",
        "",
        "## Current PAH Router",
        "",
        f"- F1: {base_row['f1']:.6f}",
        f"- MCC: {base_row['mcc']:.6f}",
        f"- Precision: {base_row['precision']:.6f}",
        f"- Recall: {base_row['recall']:.6f}",
        f"- Threshold: {base_row['threshold']:.6f}",
        "",
    ]
    if best_row is None:
        lines.extend(
            [
                "## Decision",
                "",
                "No deployable blend improved both F1 and MCC while keeping PAH recall at or above the configured floor.",
            ]
        )
    else:
        lines.extend(
            [
                "## Best Deployable Blend",
                "",
                f"- Mode: {best_row['mode']}",
                f"- Partner: `{best_row['partner_model_id']}`",
                f"- F1: {best_row['f1']:.6f} ({best_row['f1_delta_vs_base']:+.6f})",
                f"- MCC: {best_row['mcc']:.6f} ({best_row['mcc_delta_vs_base']:+.6f})",
                f"- Precision: {best_row['precision']:.6f} ({best_row['precision_delta_vs_base']:+.6f})",
                f"- Recall: {best_row['recall']:.6f} ({best_row['recall_delta_vs_base']:+.6f})",
                f"- Threshold: {best_row['threshold']:.6f}",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(args.output_dir)
    artifacts = build_artifact_map()
    predictions = load_pah_pool(args.prediction_pool)
    if BASE_PAH_MODEL_ID not in predictions:
        raise ValueError(f"Base PAH model is missing from prediction pool: {BASE_PAH_MODEL_ID}")

    base_table = pd.read_csv(ROUTER_TABLE)
    base_router_row = base_table[base_table["dataset"] == "PAH"].iloc[0].to_dict()
    base_df = predictions[BASE_PAH_MODEL_ID]
    base_y = base_df["label"].to_numpy(dtype=int)
    base_score = base_df["score"].to_numpy(dtype=float)
    base_metrics = metrics(base_y, base_score, float(base_router_row["threshold"]))
    base_metrics["model_id"] = BASE_PAH_MODEL_ID

    single_df = evaluate_single_models(predictions, artifacts)
    single_df.to_csv(dirs["metrics"] / "pah_single_artifact_scoreboard.csv", index=False)

    blend_df = evaluate_pair_blends(predictions, artifacts, BASE_PAH_MODEL_ID, base_metrics)
    blend_df.to_csv(dirs["metrics"] / "pah_blend_scoreboard.csv", index=False)

    artifact_rows = [
        {
            "model_id": model_id,
            "candidate": artifact.candidate,
            "seed": artifact.seed,
            "model_path": str(artifact.model_path),
            "schema_path": str(artifact.schema_path),
            "manifest_path": str(artifact.manifest_path),
            "scope": artifact.scope,
        }
        for model_id, artifact in sorted(artifacts.items())
    ]
    pd.DataFrame(artifact_rows).to_csv(dirs["metrics"] / "deployable_artifact_inventory.csv", index=False)

    accepted = blend_df[
        (blend_df["f1"] > base_metrics["f1"])
        & (blend_df["mcc"] > base_metrics["mcc"])
        & (blend_df["recall"] >= MIN_PAH_RECALL)
    ].copy()
    best_row = None if accepted.empty else accepted.sort_values(["f1", "mcc", "precision"], ascending=False).iloc[0]
    if best_row is not None:
        make_candidate_manifest(
            args.router_manifest,
            best_row,
            artifacts,
            dirs["manifests"] / "pah_f1_mcc_blend_router_manifest.json",
        )

    decision_rows = [
        {
            "candidate": "current_pah_router",
            **base_metrics,
            "decision": "baseline",
            "partner_model_id": "",
            "mode": "single",
        }
    ]
    if best_row is not None:
        decision_rows.append({**best_row.to_dict(), "decision": "accepted_deployable_pah_blend"})
    pd.DataFrame(decision_rows).to_csv(dirs["metrics"] / "pah_blend_decision_table.csv", index=False)
    write_report(dirs["reports"] / "pah_f1_mcc_blend_probe_summary.md", base_metrics, best_row)
    shutil.copy2(Path(__file__), args.output_dir / "scripts" / Path(__file__).name)


if __name__ == "__main__":
    main()
