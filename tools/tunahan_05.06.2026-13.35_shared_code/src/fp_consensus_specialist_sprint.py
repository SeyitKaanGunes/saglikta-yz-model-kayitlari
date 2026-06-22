#!/usr/bin/env python3
"""Consensus false-positive specialist sprint.

This extends the current FP specialist idea without changing the raw model
registry.  The current best router is treated as the baseline.  Multiple small
FP specialists are trained only on rows the baseline predicts positive, using
fold-out dev predictions and a dev-fit model for frozen holdout.  A candidate
can only flip positive -> negative, and is accepted only when dev/full metrics
move up while frozen holdout and panel guardrails remain healthy.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore", message="Skipping features without any observed values")


SCRIPT_DIR = Path(__file__).resolve().parent
FP_SCRIPT = SCRIPT_DIR / "fp_specialist_refinement_sprint.py"
spec = importlib.util.spec_from_file_location("fp_specialist_refinement_sprint", FP_SCRIPT)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not import helper script: {FP_SCRIPT}")
fp = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fp
spec.loader.exec_module(fp)
base = fp.base

PANELS = ("master", "kanser", "pah", "cftr")


@dataclass(frozen=True)
class ConsensusConfig:
    name: str
    family: str
    feature_mode: str
    panels: tuple[str, ...]
    max_depth: int | None
    min_samples_leaf: int
    n_estimators: int
    seeds: tuple[int, ...]
    aggregate: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/Users/ytuna/Desktop/SYZ"))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M")


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return args.output_dir
    run_name = args.run_name or f"Tunahan__{timestamp()}__fp_consensus_specialist_sprint"
    return base.REPO_ROOT / "ensemble" / run_name


def ensure_dirs(out: Path) -> dict[str, Path]:
    dirs = {
        "metrics": out / "metrics",
        "manifests": out / "manifests",
        "predictions": out / "predictions",
        "reports": out / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def latest_run(pattern: str, manifest_name: str) -> Path | None:
    runs: list[Path] = []
    for path in (base.REPO_ROOT / "ensemble").glob(pattern):
        if (path / "manifests" / manifest_name).exists() and (
            path / "predictions/selected_candidate_all_oof_predictions.csv"
        ).exists():
            runs.append(path)
    return sorted(runs, key=lambda p: p.name)[-1] if runs else None


def latest_baseline_run() -> tuple[Path, str]:
    current = latest_run("*__fp_specialist_refinement_sprint", "final_fp_specialist_refinement_router.json")
    if current:
        return current, "final_fp_specialist_refinement_router.json"
    guard = latest_run("*__master_guard_refinement_sprint", "final_master_guard_refinement_router.json")
    if guard:
        return guard, "final_master_guard_refinement_router.json"
    raise FileNotFoundError("No current baseline run found.")


def load_baseline(run_dir: Path, manifest_name: str, assignment: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict]:
    pred = pd.read_csv(run_dir / "predictions/selected_candidate_all_oof_predictions.csv")
    pred = pred[["dataset", "Variant_ID", "y_true", "probability", "prediction", "threshold_used"]].copy()
    pred["dataset"] = pred["dataset"].map(base.normalize_panel)
    pred["Variant_ID"] = pred["Variant_ID"].astype(str)
    pred["y_true"] = pd.to_numeric(pred["y_true"], errors="raise").astype(int)
    merged = assignment.merge(pred, on=["dataset", "Variant_ID", "y_true"], how="left")
    if merged["probability"].isna().any():
        raise ValueError(f"Baseline predictions do not align: {run_dir}")
    thresholds = {
        panel: float(merged.loc[merged["dataset"].eq(panel), "threshold_used"].median())
        for panel in PANELS
    }
    manifest = json.loads((run_dir / "manifests" / manifest_name).read_text(encoding="utf-8"))
    return (
        base.clip_prob(merged["probability"].to_numpy(dtype=float)),
        pd.to_numeric(merged["prediction"], errors="raise").astype(int).to_numpy(),
        thresholds,
        manifest,
    )


def make_model(config: ConsensusConfig, seed: int):
    if config.family == "rf":
        model = RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    else:
        model = ExtraTreesClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    return make_pipeline(SimpleImputer(strategy="median"), model)


def fit_predict_member(
    assignment: pd.DataFrame,
    x: pd.DataFrame,
    baseline_pred: np.ndarray,
    config: ConsensusConfig,
    seed: int,
) -> np.ndarray:
    split = assignment["split"].to_numpy()
    folds = pd.to_numeric(assignment["fold"], errors="coerce").fillna(-1).astype(int).to_numpy()
    y = assignment["y_true"].to_numpy(dtype=int)
    fp_target = ((baseline_pred == 1) & (y == 0)).astype(int)
    output = np.zeros(len(assignment), dtype=float)

    for panel in config.panels:
        panel_mask = assignment["dataset"].eq(panel).to_numpy()
        positive_panel = panel_mask & (baseline_pred == 1)
        dev_positive = positive_panel & (split == "dev")
        holdout_positive = positive_panel & (split == "holdout")
        if dev_positive.sum() < 30 or np.unique(fp_target[dev_positive]).size < 2:
            continue
        panel_folds = sorted(set(folds[dev_positive]) - {-1})
        for fold in panel_folds:
            valid = dev_positive & (folds == fold)
            train = dev_positive & (folds != fold)
            if valid.sum() == 0 or train.sum() < 20 or np.unique(fp_target[train]).size < 2:
                continue
            model = make_model(config, seed)
            model.fit(x.loc[train], fp_target[train])
            output[valid] = model.predict_proba(x.loc[valid])[:, 1]
        if holdout_positive.any():
            model = make_model(config, seed)
            model.fit(x.loc[dev_positive], fp_target[dev_positive])
            output[holdout_positive] = model.predict_proba(x.loc[holdout_positive])[:, 1]
    return np.clip(output, 0.0, 1.0)


def aggregate_probs(stack: np.ndarray, mode: str) -> np.ndarray:
    if mode == "median":
        return np.median(stack, axis=0)
    if mode == "q70":
        return np.quantile(stack, 0.70, axis=0)
    if mode == "q80":
        return np.quantile(stack, 0.80, axis=0)
    if mode == "max":
        return np.max(stack, axis=0)
    return np.mean(stack, axis=0)


def optimize_thresholds(
    assignment: pd.DataFrame,
    baseline_pred: np.ndarray,
    fp_probability: np.ndarray,
    config: ConsensusConfig,
    baseline_row: pd.Series,
) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    dev = assignment["split"].eq("dev").to_numpy()
    y = assignment["y_true"].to_numpy(dtype=int)
    baseline_dev = {
        panel: {
            "recall": float(baseline_row.get(f"dev_{panel}_recall", 0.0)),
            "f1": float(baseline_row.get(f"dev_{panel}_f1", 0.0)),
            "mcc": float(baseline_row.get(f"dev_{panel}_mcc", 0.0)),
        }
        for panel in config.panels
    }
    for panel in config.panels:
        panel_mask = assignment["dataset"].eq(panel).to_numpy()
        best_score = -1e9
        best_threshold = 0.99
        for threshold in np.round(np.arange(0.10, 0.951, 0.01), 3):
            pred = baseline_pred.copy().astype(int)
            pred[panel_mask & dev & (baseline_pred == 1) & (fp_probability >= threshold)] = 0
            local = panel_mask & dev
            if not local.any():
                continue
            raw = base.binary_metrics(y[local], pred[local])
            prior = base.prior_adjusted_metrics(y[local], pred[local], base.PRIMARY_PRIOR)
            score = 0.50 * prior["f1"] + 0.38 * prior["mcc"] + 0.07 * raw["specificity"] + 0.05 * raw["precision"]
            if raw["f1"] < baseline_dev[panel]["f1"] - 0.002:
                score -= 0.20
            if raw["recall"] < baseline_dev[panel]["recall"] - 0.010:
                score -= 0.15
            if panel in {"master", "pah"} and raw["mcc"] < baseline_dev[panel]["mcc"] - 0.002:
                score -= 0.15
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        thresholds[panel] = best_threshold
    return thresholds


def apply_guard(
    assignment: pd.DataFrame,
    baseline_pred: np.ndarray,
    fp_probability: np.ndarray,
    config: ConsensusConfig,
    thresholds: dict[str, float],
) -> np.ndarray:
    pred = baseline_pred.copy().astype(int)
    for panel in config.panels:
        mask = (
            assignment["dataset"].eq(panel).to_numpy()
            & (baseline_pred == 1)
            & (fp_probability >= thresholds.get(panel, 1.1))
        )
        pred[mask] = 0
    return pred


def pass_acceptance(row: pd.Series, baseline: pd.Series) -> tuple[bool, str]:
    checks: list[str] = []
    full_f1 = float(row.get("full_macro_equal_panel_f1", 0.0))
    full_mcc = float(row.get("full_macro_equal_panel_mcc", 0.0))
    dev_f1 = float(row.get("dev_macro_equal_panel_f1", 0.0))
    dev_mcc = float(row.get("dev_macro_equal_panel_mcc", 0.0))
    hold_f1 = float(row.get("holdout_macro_equal_panel_f1_prior_80", 0.0))
    hold_mcc = float(row.get("holdout_macro_equal_panel_mcc_prior_80", 0.0))
    pooled = float(row.get("full_pooled_all_rows_f1", 0.0))

    b_full_f1 = float(baseline.get("full_macro_equal_panel_f1", 0.0))
    b_full_mcc = float(baseline.get("full_macro_equal_panel_mcc", 0.0))
    b_dev_f1 = float(baseline.get("dev_macro_equal_panel_f1", 0.0))
    b_dev_mcc = float(baseline.get("dev_macro_equal_panel_mcc", 0.0))
    b_hold_f1 = float(baseline.get("holdout_macro_equal_panel_f1_prior_80", 0.0))
    b_hold_mcc = float(baseline.get("holdout_macro_equal_panel_mcc_prior_80", 0.0))
    b_pooled = float(baseline.get("full_pooled_all_rows_f1", 0.0))

    main_ok = (full_f1 > b_full_f1 + 0.00015) or (full_mcc > b_full_mcc + 0.00050 and full_f1 >= b_full_f1 - 0.00040)
    checks.append("main_gain" if main_ok else "no_main_gain")
    dev_ok = dev_f1 >= b_dev_f1 - 0.0008 and dev_mcc >= b_dev_mcc - 0.0008
    checks.append("dev_ok" if dev_ok else "dev_drop")
    holdout_ok = hold_f1 >= b_hold_f1 - 0.0010 and hold_mcc >= b_hold_mcc - 0.0010
    checks.append("holdout_ok" if holdout_ok else "holdout_failed")
    pooled_ok = pooled >= b_pooled - 0.0012
    checks.append("pooled_ok" if pooled_ok else "pooled_drop")

    panel_ok = True
    for panel in PANELS:
        if float(row.get(f"full_{panel}_f1", 0.0)) < float(baseline.get(f"full_{panel}_f1", 0.0)) - 0.002:
            panel_ok = False
        if panel in {"master", "pah"} and float(row.get(f"full_{panel}_mcc", 0.0)) < float(baseline.get(f"full_{panel}_mcc", 0.0)) - 0.001:
            panel_ok = False
    checks.append("panel_ok" if panel_ok else "panel_drop")
    return bool(main_ok and dev_ok and holdout_ok and pooled_ok and panel_ok), ";".join(checks)


def configs(smoke: bool) -> list[ConsensusConfig]:
    seeds_small = (7, 42, 2026) if smoke else (7, 13, 42, 101, 202, 404, 777, 2026)
    seeds_tight = (7, 42, 2026) if smoke else (7, 42, 101, 404, 2026)
    panel_sets = [
        ("master", "kanser"),
        ("kanser",),
        ("master",),
        ("master", "kanser", "pah"),
    ]
    if not smoke:
        panel_sets += [("master", "pah"), ("kanser", "pah")]
    modes = ["with_missing"] if smoke else ["with_missing", "rich"]
    aggs = ["mean", "median"] if smoke else ["mean", "median", "q70", "q80"]
    out: list[ConsensusConfig] = []
    for panels in panel_sets:
        for mode in modes:
            for agg in aggs:
                out.append(ConsensusConfig(f"et_consensus_{mode}_{'_'.join(panels)}_d3_l8_{agg}", "et", mode, panels, 3, 8, 220, seeds_small, agg))
                out.append(ConsensusConfig(f"et_consensus_{mode}_{'_'.join(panels)}_d4_l6_{agg}", "et", mode, panels, 4, 6, 260, seeds_small, agg))
                if not smoke:
                    out.append(ConsensusConfig(f"et_consensus_{mode}_{'_'.join(panels)}_d2_l12_{agg}", "et", mode, panels, 2, 12, 220, seeds_small, agg))
                    out.append(ConsensusConfig(f"rf_consensus_{mode}_{'_'.join(panels)}_d4_l8_{agg}", "rf", mode, panels, 4, 8, 240, seeds_tight, agg))
    return out


def prediction_frame(
    assignment: pd.DataFrame,
    candidate_id: str,
    probabilities: np.ndarray,
    predictions: np.ndarray,
    thresholds: dict[str, float],
) -> pd.DataFrame:
    out = assignment[["dataset", "fold", "Variant_ID", "y_true", "split"]].copy()
    out["candidate_id"] = candidate_id
    out["probability"] = probabilities
    out["prediction"] = predictions.astype(int)
    out["threshold_used"] = out["dataset"].map(thresholds).fillna(0.5).to_numpy(dtype=float)
    return out


def write_report(path: Path, selected: pd.Series, baseline: pd.Series, count: int, note: str) -> None:
    text = f"""# FP Consensus Specialist Sprint

Generated: {datetime.now().isoformat(timespec="seconds")}

## Baseline

- Candidate: `{baseline['candidate_id']}`
- Full OOF Macro F1/MCC: `{float(baseline['full_macro_equal_panel_f1']):.6f} / {float(baseline['full_macro_equal_panel_mcc']):.6f}`
- Frozen F1@80/MCC@80: `{float(baseline['holdout_macro_equal_panel_f1_prior_80']):.6f} / {float(baseline['holdout_macro_equal_panel_mcc_prior_80']):.6f}`

## Selected

- Candidate: `{selected['candidate_id']}`
- Acceptance: `{note}`
- Full OOF Macro F1/MCC: `{float(selected['full_macro_equal_panel_f1']):.6f} / {float(selected['full_macro_equal_panel_mcc']):.6f}`
- Frozen F1@80/MCC@80: `{float(selected['holdout_macro_equal_panel_f1_prior_80']):.6f} / {float(selected['holdout_macro_equal_panel_mcc_prior_80']):.6f}`
- MASTER F1/MCC: `{float(selected['full_master_f1']):.6f} / {float(selected['full_master_mcc']):.6f}`
- KANSER F1/MCC: `{float(selected['full_kanser_f1']):.6f} / {float(selected['full_kanser_mcc']):.6f}`

## Protocol

- Evaluated candidates: `{count}`
- Baseline router is never retrained.
- Specialists train only on baseline-positive rows and can only flip positive to negative.
- Dev specialist predictions are fold-out; frozen holdout is scored by dev-fit specialists.
- Thresholds are learned on dev only; holdout is locked final evaluation.
- Raw training CSVs are read locally and are not pushed.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = output_dir(args)
    dirs = ensure_dirs(out)

    assignment = base.load_assignment()
    baseline_run, manifest_name = latest_baseline_run()
    baseline_prob, baseline_pred, baseline_thresholds, baseline_manifest = load_baseline(baseline_run, manifest_name, assignment)
    baseline_res = base.evaluate_candidate(
        candidate_id="baseline_current_fp_specialist",
        mode="baseline",
        transform="none",
        source_ids=baseline_run.as_posix(),
        df=assignment,
        probabilities=baseline_prob,
        fixed_predictions=baseline_pred,
        fixed_thresholds=baseline_thresholds,
    )
    baseline_row = pd.Series(baseline_res.summary)

    raw = fp.load_raw_features(args.data_root, assignment)
    rows: list[dict] = [baseline_res.summary]
    threshold_rows: list[dict] = []
    payload: dict[str, tuple[np.ndarray, np.ndarray, dict[str, float], str, str]] = {
        "baseline_current_fp_specialist": (baseline_prob, baseline_pred, baseline_thresholds, "baseline", baseline_run.as_posix())
    }
    guard_threshold_payload: dict[str, dict[str, float]] = {"baseline_current_fp_specialist": {}}
    feature_cache: dict[str, pd.DataFrame] = {}

    for config in configs(args.smoke):
        try:
            if config.feature_mode not in feature_cache:
                x, _ = fp.build_feature_matrix(raw, config.feature_mode)
                feature_cache[config.feature_mode] = x
            x = feature_cache[config.feature_mode]
            member_probs = [
                fit_predict_member(assignment, x, baseline_pred, config, seed)
                for seed in config.seeds
            ]
            fp_prob = aggregate_probs(np.vstack(member_probs), config.aggregate)
            thresholds = optimize_thresholds(assignment, baseline_pred, fp_prob, config, baseline_row)
            pred = apply_guard(assignment, baseline_pred, fp_prob, config, thresholds)
        except Exception as exc:  # noqa: BLE001
            rows.append({
                "candidate_id": f"fp_consensus__{config.name}",
                "mode": "fp_consensus_error",
                "transform": config.feature_mode,
                "source_ids": json.dumps({"panels": config.panels, "family": config.family}),
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
            })
            continue

        candidate_id = f"fp_consensus__{config.name}"
        threshold_rows.append({"candidate_id": candidate_id, **thresholds})
        res = base.evaluate_candidate(
            candidate_id=candidate_id,
            mode="fp_consensus_specialist",
            transform=config.feature_mode,
            source_ids=json.dumps({
                "panels": config.panels,
                "family": config.family,
                "max_depth": config.max_depth,
                "min_samples_leaf": config.min_samples_leaf,
                "seeds": config.seeds,
                "aggregate": config.aggregate,
            }),
            df=assignment,
            probabilities=baseline_prob,
            fixed_predictions=pred,
            fixed_thresholds=baseline_thresholds,
        )
        res.summary["specialist_panels"] = ",".join(config.panels)
        res.summary["family"] = config.family
        res.summary["feature_mode"] = config.feature_mode
        res.summary["aggregate"] = config.aggregate
        res.summary["consensus_seeds"] = ",".join(map(str, config.seeds))
        res.summary["fp_thresholds_json"] = json.dumps(thresholds, sort_keys=True)
        rows.append(res.summary)
        payload[candidate_id] = (baseline_prob, pred, baseline_thresholds, "fp_consensus_specialist", res.summary["source_ids"])
        guard_threshold_payload[candidate_id] = thresholds

    summary = pd.DataFrame(rows)
    summary["passes_acceptance"] = False
    summary["acceptance_reason"] = ""
    for idx, row in summary.iterrows():
        if row.get("mode") == "fp_consensus_error":
            summary.at[idx, "acceptance_reason"] = str(row.get("error", "error"))
            continue
        ok, reason = pass_acceptance(row, baseline_row)
        summary.at[idx, "passes_acceptance"] = ok
        summary.at[idx, "acceptance_reason"] = reason

    sort_cols = [
        "passes_acceptance",
        "dev_macro_equal_panel_f1",
        "dev_macro_equal_panel_mcc",
        "full_macro_equal_panel_f1",
        "full_macro_equal_panel_mcc",
        "holdout_macro_equal_panel_mcc_prior_80",
    ]
    summary = summary.sort_values(sort_cols, ascending=[False, False, False, False, False, False])
    summary.to_csv(dirs["metrics"] / "fp_consensus_candidate_summary.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(dirs["metrics"] / "fp_consensus_thresholds.csv", index=False)

    if summary["passes_acceptance"].any():
        selected_id = str(summary.loc[summary["passes_acceptance"], "candidate_id"].iloc[0])
        note = "new_fp_consensus_candidate_passed_acceptance"
    else:
        selected_id = "baseline_current_fp_specialist"
        note = "no_consensus_candidate_cleared_guards; kept baseline"

    final = summary.head(100).copy()
    final["selected_final"] = final["candidate_id"].eq(selected_id)
    final.to_csv(dirs["metrics"] / "final_decision_table.csv", index=False)

    prob, pred, thresholds, mode, source_ids = payload[selected_id]
    guard_thresholds = guard_threshold_payload.get(selected_id, {})
    pred_all = prediction_frame(assignment, selected_id, prob, pred, thresholds)
    pred_holdout = pred_all[pred_all["split"].eq("holdout")].copy()
    pred_all.to_csv(dirs["predictions"] / "selected_candidate_all_oof_predictions.csv", index=False)
    pred_holdout.to_csv(dirs["predictions"] / "selected_candidate_holdout_predictions.csv", index=False)

    selected = summary[summary["candidate_id"].eq(selected_id)].iloc[0].to_dict()
    manifest = {
        "run_type": "fp_consensus_specialist_sprint",
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "baseline_run": baseline_run.as_posix(),
        "baseline_manifest": baseline_manifest,
        "selected_candidate_id": selected_id,
        "selected_mode": mode,
        "selected_sources": source_ids,
        "selected_thresholds": thresholds,
        "selected_base_thresholds": thresholds,
        "selected_fp_guard_thresholds": guard_thresholds,
        "selected_metrics": selected,
        "acceptance_note": note,
        "evaluated_candidates": len(summary),
        "raw_training_data_pushed": False,
        "overfit_controls": [
            "dev fold-out specialist probabilities",
            "dev-only threshold fitting",
            "frozen holdout locked evaluation",
            "positive-to-negative flips only",
            "panel F1/MCC guardrails",
        ],
    }
    base.write_json(dirs["manifests"] / "final_fp_consensus_specialist_router.json", manifest)
    write_report(dirs["reports"] / "fp_consensus_specialist_summary.md", pd.Series(selected), baseline_row, len(summary), note)
    base.write_json(
        out / "params.json",
        {
            "script": Path(__file__).relative_to(base.REPO_ROOT).as_posix(),
            "smoke": bool(args.smoke),
            "data_root": args.data_root.as_posix(),
            "baseline_run": baseline_run.as_posix(),
            "selection_rule": "dev-first consensus FP specialist; holdout locked guardrail",
        },
    )
    (out / "preprocessing.md").write_text(
        "# Preprocessing / FP Consensus Specialist\n\n"
        "Raw local train CSVs are read but not copied into the repository. Numeric values are median-imputed inside "
        "the specialist pipeline; categorical AA/CAT fields are encoded as stable category codes with optional "
        "frequency and missingness features. Specialists train only on rows the baseline router predicted positive. "
        "The final guard can only flip positive predictions to negative.\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "output_dir": out.as_posix(),
                "baseline_run": baseline_run.as_posix(),
                "selected_candidate": selected_id,
                "acceptance_note": note,
                "full_macro_f1": selected.get("full_macro_equal_panel_f1"),
                "full_macro_mcc": selected.get("full_macro_equal_panel_mcc"),
                "holdout_macro_f1_prior80": selected.get("holdout_macro_equal_panel_f1_prior_80"),
                "holdout_macro_mcc_prior80": selected.get("holdout_macro_equal_panel_mcc_prior_80"),
                "evaluated_candidates": len(summary),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
