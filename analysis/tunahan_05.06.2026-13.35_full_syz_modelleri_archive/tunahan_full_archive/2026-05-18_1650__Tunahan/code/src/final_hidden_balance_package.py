from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score

from predict_teknofest import build_output, predict_ensemble, resolve_threshold
from teknofest_report_pipeline import DATASET_ORDER, ID_COL, TARGET_COL, discover_input_files


BASELINE_CANDIDATE = "integrated_correlation_pruned_probability_ensemble"
BASELINE_DECISION_TARGET = 0.7298
F1_MCC_TOLERANCE = 0.005
MEANINGFUL_GAIN = 0.005
MIN_PRECISION = 0.48

SOURCE_MANIFEST = Path("manifests/best_integrated_ensemble.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build one safe hidden-test balanced final package from integrated night-run artifacts."
    )
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument(
        "--source-run",
        default=Path("outputs/integrated_tactical_night_run/night_run"),
        type=Path,
        help="Completed integrated tactical run directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("outputs/final_hidden_balance"),
        type=Path,
        help="Final portable package directory.",
    )
    parser.add_argument(
        "--refresh-source-run",
        action="store_true",
        help="Run integrated_tactical_night_run.py before packaging.",
    )
    parser.add_argument("--screen-configs", default=64, type=int)
    parser.add_argument("--screen-seeds", default=4, type=int)
    parser.add_argument("--final-top-configs", default=12, type=int)
    parser.add_argument("--final-seeds", default=8, type=int)
    parser.add_argument("--ensemble-pool-size", default=40, type=int)
    parser.add_argument("--bootstrap-repeats", default=160, type=int)
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip final prediction smoke files.",
    )
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def boolish(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def finite_float(value: Any, fallback: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return fallback
    return out if np.isfinite(out) else fallback


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "models": output_dir / "models",
        "schemas": output_dir / "schemas",
        "metrics": output_dir / "metrics",
        "manifests": output_dir / "manifests",
        "predictions": output_dir / "predictions",
        "reports": output_dir / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def maybe_refresh_source(args: argparse.Namespace) -> None:
    if not args.refresh_source_run:
        return
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("integrated_tactical_night_run.py")),
        "--data-root",
        str(args.data_root),
        "--output-dir",
        str(args.source_run),
        "--screen-configs",
        str(args.screen_configs),
        "--screen-seeds",
        str(args.screen_seeds),
        "--final-top-configs",
        str(args.final_top_configs),
        "--final-seeds",
        str(args.final_seeds),
        "--ensemble-pool-size",
        str(args.ensemble_pool_size),
        "--bootstrap-repeats",
        str(args.bootstrap_repeats),
    ]
    subprocess.run(cmd, check=True)


def load_decision_table(source_run: Path) -> pd.DataFrame:
    path = source_run / "metrics/final_decision_table.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing integrated final decision table: {path}")
    df = pd.read_csv(path)
    required = {
        "candidate",
        "model_type",
        "balanced_decision_score",
        "official_like_f1",
        "official_like_mcc",
        "official_like_precision",
        "kanser_f1",
        "worst_panel_f1",
        "leaderboard_proxy",
        "eligible_main",
        "diagnostic_only",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return df


def baseline_row(decision: pd.DataFrame) -> pd.Series:
    baseline = decision[decision["candidate"] == BASELINE_CANDIDATE]
    if baseline.empty:
        raise ValueError(f"Could not find baseline candidate: {BASELINE_CANDIDATE}")
    return baseline.sort_values("balanced_decision_score", ascending=False).iloc[0]


def annotate_gate(decision: pd.DataFrame, baseline: pd.Series) -> pd.DataFrame:
    out = decision.copy()
    base_f1 = finite_float(baseline["official_like_f1"])
    base_mcc = finite_float(baseline["official_like_mcc"])
    base_proxy = finite_float(baseline["leaderboard_proxy"])
    base_kanser = finite_float(baseline["kanser_f1"])
    base_worst = finite_float(baseline["worst_panel_f1"])

    def row_gate(row: pd.Series) -> dict[str, Any]:
        score = finite_float(row["balanced_decision_score"])
        f1 = finite_float(row["official_like_f1"])
        mcc = finite_float(row["official_like_mcc"])
        proxy = finite_float(row["leaderboard_proxy"])
        kanser = finite_float(row["kanser_f1"])
        worst = finite_float(row["worst_panel_f1"])
        precision = finite_float(row["official_like_precision"])
        meaningful_proxy_gain = proxy >= base_proxy + MEANINGFUL_GAIN
        meaningful_kanser_gain = kanser >= base_kanser + MEANINGFUL_GAIN
        f1_ok = f1 >= base_f1 or (
            f1 >= base_f1 - F1_MCC_TOLERANCE and meaningful_proxy_gain and meaningful_kanser_gain
        )
        mcc_ok = mcc >= base_mcc or (
            mcc >= base_mcc - F1_MCC_TOLERANCE and meaningful_proxy_gain and meaningful_kanser_gain
        )
        checks = {
            "gate_eligible_main": boolish(row["eligible_main"]),
            "gate_not_diagnostic": not boolish(row["diagnostic_only"]),
            "gate_decision_score": score > BASELINE_DECISION_TARGET,
            "gate_official_like_f1": f1_ok,
            "gate_official_like_mcc": mcc_ok,
            "gate_kanser": kanser >= base_kanser,
            "gate_worst_panel": worst >= base_worst,
            "gate_precision": precision >= MIN_PRECISION,
        }
        checks["acceptance_gate_pass"] = all(checks.values())
        checks["delta_decision_score"] = score - finite_float(baseline["balanced_decision_score"])
        checks["delta_official_like_f1"] = f1 - base_f1
        checks["delta_official_like_mcc"] = mcc - base_mcc
        checks["delta_leaderboard_proxy"] = proxy - base_proxy
        checks["delta_kanser_f1"] = kanser - base_kanser
        checks["delta_worst_panel_f1"] = worst - base_worst
        return checks

    gate_rows = [row_gate(row) for _, row in out.iterrows()]
    return pd.concat([out.reset_index(drop=True), pd.DataFrame(gate_rows)], axis=1)


def select_final_row(annotated: pd.DataFrame, baseline: pd.Series) -> tuple[pd.Series, str]:
    challengers = annotated[
        (annotated["candidate"] != BASELINE_CANDIDATE)
        & (annotated["acceptance_gate_pass"])
    ].copy()
    if challengers.empty:
        selected = annotated[annotated["candidate"] == BASELINE_CANDIDATE].iloc[0]
        return selected, "fallback_baseline_no_challenger_passed_gate"
    sort_cols = [
        "balanced_decision_score",
        "official_like_f1",
        "official_like_mcc",
        "kanser_f1",
        "worst_panel_f1",
        "leaderboard_proxy",
    ]
    return challengers.sort_values(sort_cols, ascending=False).iloc[0], "promoted_challenger_passed_gate"


def source_base_dir(source_manifest_path: Path, manifest: dict[str, Any]) -> Path:
    base = Path(manifest.get("base_dir", source_manifest_path.parent))
    if not base.is_absolute():
        base = source_manifest_path.parent / base
    return base


def resolve_manifest_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def copy_member_files(member: dict[str, Any], base_dir: Path, dirs: dict[str, Path]) -> dict[str, Any]:
    model_src = resolve_manifest_path(base_dir, member["model_path"])
    schema_src = resolve_manifest_path(base_dir, member["schema_path"])
    if not model_src.exists():
        raise FileNotFoundError(f"Missing source model: {model_src}")
    if not schema_src.exists():
        raise FileNotFoundError(f"Missing source schema: {schema_src}")

    model_dst = dirs["models"] / model_src.name
    schema_dst = dirs["schemas"] / schema_src.name
    shutil.copy2(model_src, model_dst)
    shutil.copy2(schema_src, schema_dst)

    copied = dict(member)
    copied["model_path"] = f"models/{model_dst.name}"
    copied["schema_path"] = f"schemas/{schema_dst.name}"
    return copied


def normalized_global_policy(policy: dict[str, Any]) -> dict[str, Any]:
    primary = finite_float(policy.get("primary_threshold", 0.5), 0.5)
    global_threshold = finite_float(policy.get("global_threshold", primary), primary)
    mcc_threshold = finite_float(policy.get("mcc_threshold", global_threshold), global_threshold)
    return {
        "primary_threshold": primary,
        "global_threshold": global_threshold,
        "mcc_threshold": mcc_threshold,
        "panel_thresholds": {name: global_threshold for name in DATASET_ORDER},
        "threshold_sources": {
            "global_threshold": "official_like_master f1_tuned threshold from integrated tactical run",
            "mcc_threshold": "official_like_master mcc_tuned threshold from integrated tactical run",
            "panel_thresholds": "not promoted; global threshold reused for every panel in final safe package",
        },
    }


def find_manifest_member(manifest: dict[str, Any], model_id: str) -> dict[str, Any] | None:
    ensembles = [manifest.get("global_ensemble", {})]
    ensembles.extend(manifest.get("panel_ensembles", {}).values())
    for ensemble in ensembles:
        for member in ensemble.get("members", []):
            if str(member.get("model_id")) == model_id:
                return member
    return None


def build_final_manifest(
    selected: pd.Series,
    selection_reason: str,
    source_run: Path,
    dirs: dict[str, Path],
) -> tuple[Path, str]:
    source_manifest_path = source_run / SOURCE_MANIFEST
    if not source_manifest_path.exists():
        raise FileNotFoundError(f"Missing source ensemble manifest: {source_manifest_path}")
    source_manifest = read_json(source_manifest_path)
    base_dir = source_base_dir(source_manifest_path, source_manifest)
    policy = normalized_global_policy(source_manifest.get("threshold_policy", {}))
    candidate = str(selected["candidate"])
    model_type = str(selected["model_type"])

    if candidate == BASELINE_CANDIDATE or "Ensemble" in model_type:
        source_members = source_manifest.get("global_ensemble", {}).get("members", [])
        if not source_members:
            raise ValueError("Source global ensemble has no members.")
        final_members = [copy_member_files(member, base_dir, dirs) for member in source_members]
        package_mode = "global_probability_ensemble"
    else:
        member = find_manifest_member(source_manifest, str(selected.get("model_id", "")))
        if member is None:
            source_members = source_manifest.get("global_ensemble", {}).get("members", [])
            final_members = [copy_member_files(src, base_dir, dirs) for src in source_members]
            package_mode = "fallback_global_probability_ensemble_missing_single_export"
        else:
            final_members = [copy_member_files(member, base_dir, dirs)]
            package_mode = "single_member_ensemble"

    manifest = {
        "base_dir": "..",
        "selection_summary": {
            "selected_candidate": candidate,
            "selected_model_type": model_type,
            "selection_reason": selection_reason,
            "package_mode": package_mode,
            "member_count": len(final_members),
            "policy": "one safe hidden-test balanced global ensemble; panel thresholds are not promoted",
        },
        "global_ensemble": {
            "mode": "average",
            "members": final_members,
        },
        "panel_ensembles": {},
        "threshold_policy": policy,
    }
    final_manifest_path = dirs["manifests"] / "final_safe_ensemble.json"
    write_json(final_manifest_path, manifest)
    return final_manifest_path, package_mode


def write_guardrail_outputs(
    annotated: pd.DataFrame,
    baseline: pd.Series,
    selected: pd.Series,
    selection_reason: str,
    package_mode: str,
    dirs: dict[str, Path],
) -> None:
    annotated.to_csv(dirs["metrics"] / "final_decision_table.csv", index=False)
    baseline_metrics = {f"baseline_{k}": baseline.get(k) for k in baseline.index}
    selected_metrics = {f"selected_{k}": selected.get(k) for k in selected.index}
    guardrail = {
        "baseline_candidate": BASELINE_CANDIDATE,
        "selected_candidate": selected.get("candidate"),
        "selection_reason": selection_reason,
        "package_mode": package_mode,
        "baseline_decision_target": BASELINE_DECISION_TARGET,
        "f1_mcc_tolerance": F1_MCC_TOLERANCE,
        "meaningful_gain": MEANINGFUL_GAIN,
        "min_precision": MIN_PRECISION,
        "accepted_challenger_count": int(
            ((annotated["candidate"] != BASELINE_CANDIDATE) & annotated["acceptance_gate_pass"]).sum()
        ),
        **baseline_metrics,
        **selected_metrics,
    }
    pd.DataFrame([guardrail]).to_csv(dirs["metrics"] / "final_guardrail_report.csv", index=False)

    compact_cols = [
        "candidate",
        "model_type",
        "seed",
        "balanced_decision_score",
        "leaderboard_proxy",
        "official_like_f1",
        "official_like_mcc",
        "official_like_precision",
        "kanser_f1",
        "worst_panel_f1",
        "acceptance_gate_pass",
    ]
    annotated[compact_cols].head(20).to_csv(dirs["metrics"] / "final_top20_compact.csv", index=False)


def write_leakage_audit(dirs: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for schema_path in sorted(dirs["schemas"].glob("*.json")):
        schema = read_json(schema_path)
        features = set(schema.get("feature_columns", []))
        leaked = sorted(features.intersection({ID_COL, TARGET_COL}))
        rows.append(
            {
                "schema": str(schema_path),
                "feature_count": len(features),
                "leakage_features": ",".join(leaked),
                "passes": not leaked,
            }
        )
    audit = pd.DataFrame(rows)
    audit.to_csv(dirs["metrics"] / "final_leakage_audit.csv", index=False)
    return audit


def write_smoke_predictions(data_root: Path, final_manifest_path: Path, dirs: dict[str, Path]) -> pd.DataFrame:
    files = discover_input_files(data_root)
    manifest = read_json(final_manifest_path)
    policy = manifest.get("threshold_policy", {})
    rows = []
    for dataset in DATASET_ORDER:
        raw = pd.read_csv(files[dataset], low_memory=False)
        probabilities, metadata = predict_ensemble(raw, final_manifest_path, dataset)
        threshold = resolve_threshold(policy, dataset, "global", None)
        output = build_output(
            raw=raw,
            panel=dataset,
            probabilities=probabilities,
            threshold=threshold,
            model_mode="ensemble",
            metadata=metadata,
        )
        out_path = dirs["predictions"] / f"final_smoke_{dataset.lower()}.csv"
        output.to_csv(out_path, index=False)

        y_true = pd.to_numeric(output[TARGET_COL], errors="coerce") if TARGET_COL in output.columns else None
        y_pred = output["prediction"].astype(int)
        row = {
            "dataset": dataset,
            "rows": len(output),
            "output": str(out_path),
            "threshold": threshold,
            "positive_rate": float(y_pred.mean()),
        }
        if y_true is not None and y_true.notna().all():
            row.update(
                {
                    "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                    "mcc": float(matthews_corrcoef(y_true, y_pred)),
                    "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                    "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                }
            )
        rows.append(row)
    smoke = pd.DataFrame(rows)
    smoke.to_csv(dirs["metrics"] / "final_smoke_metrics.csv", index=False)
    return smoke


def copy_supporting_metrics(source_run: Path, dirs: dict[str, Path]) -> None:
    support_files = [
        "metrics/integrated_candidate_summary.csv",
        "metrics/stacking_ensemble_metrics.csv",
        "metrics/correlation_pruned_ensemble_selection.csv",
        "metrics/threshold_bootstrap.csv",
        "metrics/precision_guard_thresholds.csv",
        "metrics/adversarial_shift_audit.csv",
        "metrics/source_tactic_matrix.csv",
    ]
    for rel in support_files:
        src = source_run / rel
        if src.exists():
            shutil.copy2(src, dirs["metrics"] / f"source_{src.name}")


def write_final_readme(
    output_dir: Path,
    source_run: Path,
    selected: pd.Series,
    selection_reason: str,
    package_mode: str,
    final_manifest_path: Path,
    smoke: pd.DataFrame | None,
) -> None:
    def display_path(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(Path.cwd().resolve()))
        except ValueError:
            return str(path)

    selected_name = str(selected["candidate"])
    manifest_display = display_path(final_manifest_path)
    source_run_display = display_path(source_run)
    output_dir_display = display_path(output_dir)
    lines = [
        "# Final Hidden-Balance Package",
        "",
        "This is the single safe final package selected by the hidden-test balance gate.",
        "",
        "## Decision",
        "",
        f"- Selected candidate: `{selected_name}`",
        f"- Selection reason: `{selection_reason}`",
        f"- Package mode: `{package_mode}`",
        f"- Balanced decision score: `{finite_float(selected['balanced_decision_score']):.4f}`",
        f"- Leaderboard proxy: `{finite_float(selected['leaderboard_proxy']):.4f}`",
        f"- Official-like F1/MCC/precision: `{finite_float(selected['official_like_f1']):.4f}` / `{finite_float(selected['official_like_mcc']):.4f}` / `{finite_float(selected['official_like_precision']):.4f}`",
        f"- KANSER / worst-panel F1: `{finite_float(selected['kanser_f1']):.4f}` / `{finite_float(selected['worst_panel_f1']):.4f}`",
        "",
        "## Predict",
        "",
        "```bash",
        ".venv/bin/python src/predict_teknofest.py path/to/test.csv \\",
        f"  --model-mode ensemble --ensemble-manifest {manifest_display} \\",
        "  --threshold-mode global \\",
        "  --output outputs/final_hidden_balance/predictions/test_predictions.csv",
        "```",
        "",
        "## Reproduce Package",
        "",
        "```bash",
        ".venv/bin/python src/final_hidden_balance_package.py \\",
        "  --data-root . \\",
        f"  --source-run {source_run_display} \\",
        f"  --output-dir {output_dir_display}",
        "```",
        "",
        "## Optional Full Night Run Refresh",
        "",
        "```bash",
        ".venv/bin/python src/final_hidden_balance_package.py \\",
        "  --data-root . \\",
        f"  --source-run {source_run_display} \\",
        f"  --output-dir {output_dir_display} \\",
        "  --refresh-source-run",
        "```",
        "",
        "## Guardrails",
        "",
        "- Final thresholds are global; panel thresholds are not promoted.",
        "- Panel no-overlap oracle thresholds are not used in the final policy.",
        "- `Variant_ID` and `Label` are forbidden in final schema feature lists.",
    ]
    if smoke is not None and not smoke.empty:
        lines.extend(
            [
                "",
                "## Smoke Metrics",
                "",
                "| dataset | rows | threshold | positive_rate | f1 | mcc | precision | recall |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in smoke.to_dict("records"):
            lines.append(
                f"| {row['dataset']} | {int(row['rows'])} | {row['threshold']:.3f} | "
                f"{row['positive_rate']:.4f} | {row.get('f1', float('nan')):.4f} | "
                f"{row.get('mcc', float('nan')):.4f} | {row.get('precision', float('nan')):.4f} | "
                f"{row.get('recall', float('nan')):.4f} |"
            )
    (output_dir / "FINAL_README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    source_run = args.source_run.resolve()
    output_dir = args.output_dir.resolve()

    maybe_refresh_source(args)
    dirs = ensure_dirs(output_dir)
    decision = load_decision_table(source_run)
    baseline = baseline_row(decision)
    annotated = annotate_gate(decision, baseline)
    selected, reason = select_final_row(annotated, baseline)
    final_manifest_path, package_mode = build_final_manifest(selected, reason, source_run, dirs)
    write_guardrail_outputs(annotated, baseline, selected, reason, package_mode, dirs)
    copy_supporting_metrics(source_run, dirs)
    leakage = write_leakage_audit(dirs)
    if not leakage.empty and not bool(leakage["passes"].all()):
        raise RuntimeError("Final leakage audit failed; see metrics/final_leakage_audit.csv")

    smoke = None
    if not args.skip_smoke:
        smoke = write_smoke_predictions(data_root, final_manifest_path, dirs)

    write_final_readme(output_dir, source_run, selected, reason, package_mode, final_manifest_path, smoke)
    print(f"Final hidden-balance package written to {output_dir}")
    print(f"Selected: {selected['candidate']} ({reason})")
    print(f"Manifest: {final_manifest_path}")


if __name__ == "__main__":
    main()
