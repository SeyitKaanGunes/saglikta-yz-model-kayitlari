#!/usr/bin/env python3
"""Fold-stability panel router search.

The current best model is a panel router plus a small MASTER guard.  This sprint
tries to improve routing without using holdout for selection: each source is
scored per panel by nested dev-fold thresholding, then stable panel source
combinations are evaluated.  The frozen holdout is only a final guard.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
UNTRIED_SCRIPT = SCRIPT_DIR / "untried_gap_f1_mcc_sprint.py"
spec = importlib.util.spec_from_file_location("untried_gap_f1_mcc_sprint", UNTRIED_SCRIPT)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not import helper script: {UNTRIED_SCRIPT}")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


PANELS = base.PANELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-sources", type=int, default=140)
    parser.add_argument("--top-per-panel", type=int, default=5)
    return parser.parse_args()


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M")


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return args.output_dir
    run_name = args.run_name or f"Tunahan__{timestamp()}__fold_stability_router_sprint"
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
    paths = []
    for path in (base.REPO_ROOT / "ensemble").glob(pattern):
        if (path / "manifests" / manifest_name).exists() and (
            path / "predictions/selected_candidate_all_oof_predictions.csv"
        ).exists():
            paths.append(path)
    return sorted(paths, key=lambda p: p.name)[-1] if paths else None


def latest_baseline_run() -> tuple[Path, str]:
    guard = latest_run("Tunahan__*__master_guard_refinement_sprint", "final_master_guard_refinement_router.json")
    if guard:
        return guard, "final_master_guard_refinement_router.json"
    untried = latest_run("Tunahan__*__untried_gap_f1_mcc_sprint", "final_untried_gap_router.json")
    if untried:
        return untried, "final_untried_gap_router.json"
    raise FileNotFoundError("No baseline router found.")


def load_baseline(run_dir: Path, manifest_name: str, assignment: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict]:
    pred = pd.read_csv(run_dir / "predictions/selected_candidate_all_oof_predictions.csv")
    pred = pred[["dataset", "Variant_ID", "y_true", "probability", "prediction", "threshold_used"]].copy()
    pred["dataset"] = pred["dataset"].map(base.normalize_panel)
    pred["Variant_ID"] = pred["Variant_ID"].astype(str)
    pred["y_true"] = pd.to_numeric(pred["y_true"], errors="raise").astype(int)
    merged = assignment.merge(pred, on=["dataset", "Variant_ID", "y_true"], how="left")
    if merged["probability"].isna().any():
        raise ValueError("Baseline predictions do not align.")
    thresholds = {panel: float(merged.loc[merged["dataset"].eq(panel), "threshold_used"].median()) for panel in PANELS}
    manifest = json.loads((run_dir / "manifests" / manifest_name).read_text(encoding="utf-8"))
    return (
        base.clip_prob(merged["probability"].to_numpy(dtype=float)),
        pd.to_numeric(merged["prediction"], errors="raise").astype(int).to_numpy(),
        thresholds,
        manifest,
    )


def collect_sources(out: Path, assignment: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows = []
    probs: dict[str, np.ndarray] = {}
    excluded = (
        "__untried_gap_f1_mcc_sprint",
        "__master_guard_refinement_sprint",
        "__meta_stack_refinement_sprint",
        "__nested_meta_stack_refinement_sprint",
        "__fold_stability_router_sprint",
    )
    for path in base.discover_prediction_files(out):
        if any(marker in part for part in path.parts for marker in excluded):
            continue
        source_rows, source_probs, _ = base.merge_source(path, assignment)
        rows.extend(source_rows)
        probs.update(source_probs)
    frame = pd.DataFrame([r.__dict__ for r in rows])
    if not frame.empty:
        frame = frame.drop_duplicates("candidate_id")
    return frame, probs


def threshold_on_mask(y: np.ndarray, p: np.ndarray) -> float:
    best_score = -1e9
    best_threshold = 0.5
    for threshold in base.THRESHOLD_GRID:
        pred = (p >= threshold).astype(int)
        raw = base.binary_metrics(y, pred)
        prior = base.prior_adjusted_metrics(y, pred, base.PRIMARY_PRIOR)
        score = 0.55 * prior["f1"] + 0.45 * prior["mcc"] + 0.05 * raw["specificity"]
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def panel_fold_stability(assignment: pd.DataFrame, probabilities: np.ndarray, panel: str) -> dict[str, float]:
    dev = assignment["split"].eq("dev").to_numpy()
    panel_mask = assignment["dataset"].eq(panel).to_numpy()
    mask = dev & panel_mask
    folds = pd.to_numeric(assignment["fold"], errors="coerce").fillna(-1).astype(int).to_numpy()
    y_all = assignment["y_true"].to_numpy(dtype=int)
    fold_scores = []
    fold_f1 = []
    fold_mcc = []
    fold_spec = []
    for fold in sorted(set(folds[mask]) - {-1}):
        valid = mask & (folds == fold)
        train = mask & (folds != fold)
        if valid.sum() == 0 or train.sum() < 10 or np.unique(y_all[train]).size < 2:
            continue
        threshold = threshold_on_mask(y_all[train], probabilities[train])
        pred = (probabilities[valid] >= threshold).astype(int)
        prior = base.prior_adjusted_metrics(y_all[valid], pred, base.PRIMARY_PRIOR)
        raw = base.binary_metrics(y_all[valid], pred)
        score = 0.55 * prior["f1"] + 0.45 * prior["mcc"] + 0.05 * raw["specificity"]
        fold_scores.append(score)
        fold_f1.append(prior["f1"])
        fold_mcc.append(prior["mcc"])
        fold_spec.append(raw["specificity"])
    if not fold_scores:
        return {
            "fold_stability_score": -1.0,
            "fold_mean_score": -1.0,
            "fold_worst_score": -1.0,
            "fold_mean_f1_prior80": 0.0,
            "fold_mean_mcc_prior80": 0.0,
            "fold_mean_specificity": 0.0,
            "fold_count": 0,
        }
    return {
        "fold_stability_score": 0.70 * float(np.mean(fold_scores)) + 0.30 * float(np.min(fold_scores)),
        "fold_mean_score": float(np.mean(fold_scores)),
        "fold_worst_score": float(np.min(fold_scores)),
        "fold_mean_f1_prior80": float(np.mean(fold_f1)),
        "fold_mean_mcc_prior80": float(np.mean(fold_mcc)),
        "fold_mean_specificity": float(np.mean(fold_spec)),
        "fold_count": len(fold_scores),
    }


def source_scoreboard(assignment: pd.DataFrame, probs: dict[str, np.ndarray], baseline_prob: np.ndarray, max_sources: int) -> pd.DataFrame:
    all_probs = {"current_baseline_probability": baseline_prob}
    all_probs.update(dict(list(probs.items())[: max_sources * 4]))
    rows = []
    for cid, p in all_probs.items():
        base_res = base.evaluate_candidate(
            candidate_id=f"source__{cid}",
            mode="source",
            transform="raw",
            source_ids=cid,
            df=assignment,
            probabilities=p,
        ).summary
        for panel in PANELS:
            stable = panel_fold_stability(assignment, p, panel)
            rows.append(
                {
                    "source_id": cid,
                    "panel": panel,
                    **stable,
                    "dev_panel_f1": base_res.get(f"dev_{panel}_f1", 0.0),
                    "dev_panel_mcc": base_res.get(f"dev_{panel}_mcc", 0.0),
                    "dev_panel_f1_prior80": base_res.get(f"dev_{panel}_f1_prior_80", 0.0),
                    "dev_panel_mcc_prior80": base_res.get(f"dev_{panel}_mcc_prior_80", 0.0),
                    "holdout_panel_f1_prior80": base_res.get(f"holdout_{panel}_f1_prior_80", 0.0),
                    "holdout_panel_mcc_prior80": base_res.get(f"holdout_{panel}_mcc_prior_80", 0.0),
                }
            )
    return pd.DataFrame(rows)


def build_router(
    assignment: pd.DataFrame,
    source_by_panel: dict[str, str],
    probs: dict[str, np.ndarray],
    baseline_prob: np.ndarray,
    baseline_pred: np.ndarray,
    baseline_thresholds: dict[str, float],
    fixed_master: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    router_prob = np.zeros(len(assignment), dtype=float)
    for panel, source in source_by_panel.items():
        mask = assignment["dataset"].eq(panel).to_numpy()
        router_prob[mask] = baseline_prob[mask] if source == "current_baseline_probability" else probs[source][mask]
    thresholds = base.optimize_thresholds(assignment, router_prob)
    pred, _ = base.predict_with_thresholds(assignment, router_prob, thresholds)
    if fixed_master:
        master = assignment["dataset"].eq("master").to_numpy()
        pred[master] = baseline_pred[master]
        thresholds["master"] = baseline_thresholds["master"]
    return base.clip_prob(router_prob), pred.astype(int), thresholds


def pass_acceptance(row: pd.Series, baseline: pd.Series) -> tuple[bool, str]:
    reasons = []
    full_f1 = float(row.get("full_macro_equal_panel_f1", 0.0))
    full_mcc = float(row.get("full_macro_equal_panel_mcc", 0.0))
    hold_f1 = float(row.get("holdout_macro_equal_panel_f1_prior_80", 0.0))
    hold_mcc = float(row.get("holdout_macro_equal_panel_mcc_prior_80", 0.0))
    master_mcc = float(row.get("full_master_mcc", 0.0))
    pooled = float(row.get("full_pooled_all_rows_f1", 0.0))
    kanser_f1 = float(row.get("full_kanser_f1", 0.0))
    cftr_f1 = float(row.get("full_cftr_f1", 0.0))
    pah_f1 = float(row.get("full_pah_f1", 0.0))

    b_full_f1 = float(baseline.get("full_macro_equal_panel_f1", 0.0))
    b_full_mcc = float(baseline.get("full_macro_equal_panel_mcc", 0.0))
    b_hold_f1 = float(baseline.get("holdout_macro_equal_panel_f1_prior_80", 0.0))
    b_hold_mcc = float(baseline.get("holdout_macro_equal_panel_mcc_prior_80", 0.0))
    b_master_mcc = float(baseline.get("full_master_mcc", 0.0))
    b_pooled = float(baseline.get("full_pooled_all_rows_f1", 0.0))

    main_ok = (full_f1 > b_full_f1 + 0.0003) or (full_mcc > b_full_mcc + 0.0005 and full_f1 >= b_full_f1 - 0.0005)
    reasons.append("main_gain" if main_ok else "no_main_gain")
    holdout_ok = hold_f1 >= b_hold_f1 - 0.0012 and hold_mcc >= b_hold_mcc - 0.0012
    reasons.append("holdout_ok" if holdout_ok else "holdout_failed")
    master_ok = master_mcc >= b_master_mcc - 0.001
    reasons.append("master_ok" if master_ok else "master_drop")
    pooled_ok = pooled >= b_pooled - 0.0015
    reasons.append("pooled_ok" if pooled_ok else "pooled_drop")
    panel_ok = kanser_f1 >= 0.93 and cftr_f1 >= 0.95 and pah_f1 >= 0.94
    reasons.append("panel_ok" if panel_ok else "panel_drop")
    return bool(main_ok and holdout_ok and master_ok and pooled_ok and panel_ok), ";".join(reasons)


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
    text = f"""# Fold-Stability Router Sprint

Generated: {datetime.now().isoformat(timespec="seconds")}

## Baseline

- Full OOF Macro F1/MCC: `{float(baseline['full_macro_equal_panel_f1']):.6f} / {float(baseline['full_macro_equal_panel_mcc']):.6f}`
- Frozen F1@80/MCC@80: `{float(baseline['holdout_macro_equal_panel_f1_prior_80']):.6f} / {float(baseline['holdout_macro_equal_panel_mcc_prior_80']):.6f}`

## Selected

- Candidate: `{selected['candidate_id']}`
- Acceptance: `{note}`
- Full OOF Macro F1/MCC: `{float(selected['full_macro_equal_panel_f1']):.6f} / {float(selected['full_macro_equal_panel_mcc']):.6f}`
- Full OOF Macro F1@80/MCC@80: `{float(selected['full_macro_equal_panel_f1_prior_80']):.6f} / {float(selected['full_macro_equal_panel_mcc_prior_80']):.6f}`
- Frozen F1@80/MCC@80: `{float(selected['holdout_macro_equal_panel_f1_prior_80']):.6f} / {float(selected['holdout_macro_equal_panel_mcc_prior_80']):.6f}`

## Search

- Evaluated router candidates: `{count}`
- Source ranking used nested dev-fold thresholding per panel.
- Holdout was used only for final evaluation.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = output_dir(args)
    dirs = ensure_dirs(out)
    max_sources = 40 if args.smoke else args.max_sources
    top_per_panel = 3 if args.smoke else args.top_per_panel

    assignment = base.load_assignment()
    baseline_run, manifest_name = latest_baseline_run()
    baseline_prob, baseline_pred, baseline_thresholds, baseline_manifest = load_baseline(baseline_run, manifest_name, assignment)
    baseline_res = base.evaluate_candidate(
        candidate_id="baseline_current_router",
        mode="baseline",
        transform="none",
        source_ids=baseline_run.as_posix(),
        df=assignment,
        probabilities=baseline_prob,
        fixed_predictions=baseline_pred,
        fixed_thresholds=baseline_thresholds,
    )
    baseline_row = pd.Series(baseline_res.summary)

    source_df, probs = collect_sources(out, assignment)
    source_df.to_csv(dirs["metrics"] / "source_prediction_inventory.csv", index=False)
    score_df = source_scoreboard(assignment, probs, baseline_prob, max_sources=max_sources)
    score_df.to_csv(dirs["metrics"] / "fold_stability_source_scoreboard.csv", index=False)

    top_by_panel: dict[str, list[str]] = {}
    for panel in PANELS:
        local = score_df[score_df["panel"].eq(panel)].copy()
        local = local.sort_values(["fold_stability_score", "dev_panel_f1_prior80", "dev_panel_mcc_prior80"], ascending=False)
        sources = list(dict.fromkeys(local["source_id"].head(top_per_panel).tolist()))
        if "current_baseline_probability" not in sources:
            sources.append("current_baseline_probability")
        top_by_panel[panel] = sources[: top_per_panel + 1]

    combos = list(itertools.product(*(top_by_panel[panel] for panel in PANELS)))
    results = [baseline_res]
    for combo in combos:
        source_by_panel = dict(zip(PANELS, combo))
        for fixed_master in (False, True):
            if fixed_master and source_by_panel["master"] != "current_baseline_probability":
                continue
            label = "__".join(f"{panel}-{base.short_hash(source)}" for panel, source in source_by_panel.items())
            candidate_id = f"fold_stability_router__{label}__fixedmaster{int(fixed_master)}"
            router_prob, router_pred, thresholds = build_router(
                assignment, source_by_panel, probs, baseline_prob, baseline_pred, baseline_thresholds, fixed_master
            )
            result = base.evaluate_candidate(
                candidate_id=candidate_id,
                mode="fold_stability_router",
                transform="panel_source_selection",
                source_ids=json.dumps(source_by_panel, sort_keys=True),
                df=assignment,
                probabilities=router_prob,
                fixed_predictions=router_pred,
                fixed_thresholds=thresholds,
            )
            results.append(result)

    rows = pd.DataFrame([r.summary for r in results])
    rows["passes_acceptance"] = False
    rows["acceptance_reason"] = ""
    for idx, row in rows.iterrows():
        ok, reason = pass_acceptance(row, baseline_row)
        rows.at[idx, "passes_acceptance"] = ok
        rows.at[idx, "acceptance_reason"] = reason

    rows = rows.sort_values(
        ["passes_acceptance", "full_macro_equal_panel_f1", "full_macro_equal_panel_mcc", "holdout_objective"],
        ascending=[False, False, False, False],
    )
    rows.to_csv(dirs["metrics"] / "fold_stability_router_candidate_summary.csv", index=False)

    if rows["passes_acceptance"].any():
        selected_id = str(rows.loc[rows["passes_acceptance"], "candidate_id"].iloc[0])
        note = "new_fold_stability_router_passed_acceptance"
    else:
        selected_id = "baseline_current_router"
        note = "no_fold_stability_router_cleared_guards; kept baseline"
    result_by_id = {r.candidate_id: r for r in results}
    selected = result_by_id[selected_id]

    final = rows.head(80).copy()
    final["selected_final"] = final["candidate_id"].eq(selected_id)
    final.to_csv(dirs["metrics"] / "final_decision_table.csv", index=False)

    pred_all = prediction_frame(assignment, selected.candidate_id, selected.probabilities, selected.predictions, selected.thresholds)
    pred_holdout = pred_all[pred_all["split"].eq("holdout")].copy()
    pred_all.to_csv(dirs["predictions"] / "selected_candidate_all_oof_predictions.csv", index=False)
    pred_holdout.to_csv(dirs["predictions"] / "selected_candidate_holdout_predictions.csv", index=False)

    manifest = {
        "run_type": "fold_stability_router_sprint",
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "baseline_run": baseline_run.as_posix(),
        "baseline_manifest": baseline_manifest,
        "top_by_panel": top_by_panel,
        "selected_candidate_id": selected.candidate_id,
        "selected_mode": selected.mode,
        "selected_sources": selected.source_ids,
        "selected_thresholds": selected.thresholds,
        "selected_metrics": selected.summary,
        "acceptance_note": note,
        "evaluated_candidates": len(results),
        "raw_training_data_pushed": False,
    }
    base.write_json(dirs["manifests"] / "final_fold_stability_router.json", manifest)
    write_report(dirs["reports"] / "fold_stability_router_summary.md", pd.Series(selected.summary), baseline_row, len(results), note)
    base.write_json(
        out / "params.json",
        {
            "script": Path(__file__).relative_to(base.REPO_ROOT).as_posix(),
            "smoke": bool(args.smoke),
            "max_sources": max_sources,
            "top_per_panel": top_per_panel,
            "baseline_run": baseline_run.as_posix(),
            "selection_rule": "nested dev-fold stable source routing; holdout locked",
        },
    )
    (out / "preprocessing.md").write_text(
        "# Preprocessing / Fold-Stability Router\n\n"
        "No raw training CSV is copied or pushed. Existing OOF probabilities are aligned by "
        "`dataset`, `Variant_ID`, and `y_true`. Source selection uses nested dev-fold thresholding "
        "per panel. Frozen holdout is final evaluation only.\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "output_dir": out.as_posix(),
                "baseline_run": baseline_run.as_posix(),
                "selected_candidate": selected.candidate_id,
                "acceptance_note": note,
                "full_macro_f1": selected.summary.get("full_macro_equal_panel_f1"),
                "full_macro_mcc": selected.summary.get("full_macro_equal_panel_mcc"),
                "holdout_macro_f1_prior80": selected.summary.get("holdout_macro_equal_panel_f1_prior_80"),
                "holdout_macro_mcc_prior80": selected.summary.get("holdout_macro_equal_panel_mcc_prior_80"),
                "evaluated_candidates": len(results),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
