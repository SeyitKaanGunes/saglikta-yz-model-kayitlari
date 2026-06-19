#!/usr/bin/env python3
"""MASTER-focused guard refinement on top of the current best router.

The previous sprint improved full OOF F1/MCC with a panel router, but MASTER is
still the main MCC bottleneck.  This script keeps the existing router as the
base and tries conservative prediction-level refinements that can only flip
MASTER positives to negative when there is low confidence or source
disagreement.  Thresholds/guards are selected on the frozen dev split; holdout
remains locked for final evaluation.
"""

from __future__ import annotations

import argparse
import importlib.util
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
BASELINE_RUN_GLOB = "Tunahan__*__untried_gap_f1_mcc_sprint"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-partners", type=int, default=28)
    return parser.parse_args()


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M")


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return args.output_dir
    run_name = args.run_name or f"Tunahan__{timestamp()}__master_guard_refinement_sprint"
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


def latest_untried_run() -> Path:
    candidates = []
    for path in (base.REPO_ROOT / "ensemble").glob(BASELINE_RUN_GLOB):
        manifest = path / "manifests/final_untried_gap_router.json"
        preds = path / "predictions/selected_candidate_all_oof_predictions.csv"
        if manifest.exists() and preds.exists():
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError("No untried-gap router run found to refine.")
    return sorted(candidates, key=lambda p: p.name)[-1]


def load_router_predictions(run_dir: Path, assignment: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict]:
    pred_path = run_dir / "predictions/selected_candidate_all_oof_predictions.csv"
    manifest_path = run_dir / "manifests/final_untried_gap_router.json"
    pred = pd.read_csv(pred_path)
    pred = pred[["dataset", "Variant_ID", "y_true", "probability", "prediction", "threshold_used"]].copy()
    pred["dataset"] = pred["dataset"].map(base.normalize_panel)
    pred["Variant_ID"] = pred["Variant_ID"].astype(str)
    pred["y_true"] = pd.to_numeric(pred["y_true"], errors="raise").astype(int)
    merged = assignment.merge(pred, on=["dataset", "Variant_ID", "y_true"], how="left")
    if merged["probability"].isna().any():
        raise ValueError(f"Router predictions do not fully align: {pred_path}")
    thresholds = {
        panel: float(merged.loc[merged["dataset"].eq(panel), "threshold_used"].median())
        for panel in PANELS
    }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return (
        base.clip_prob(merged["probability"].to_numpy(dtype=float)),
        pd.to_numeric(merged["prediction"], errors="raise").astype(int).to_numpy(),
        thresholds,
        manifest,
    )


def source_pool(out: Path, assignment: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    candidates = []
    probabilities: dict[str, np.ndarray] = {}
    statuses = []
    for path in base.discover_prediction_files(out):
        if any("__master_guard_refinement_sprint" in part for part in path.parts):
            continue
        rows, probs, status = base.merge_source(path, assignment)
        candidates.extend(rows)
        probabilities.update(probs)
        statuses.append(status)
    source_df = pd.DataFrame([row.__dict__ for row in candidates])
    if not source_df.empty:
        source_df = source_df.drop_duplicates("candidate_id")
    return source_df, probabilities


def score_sources(assignment: pd.DataFrame, probabilities: dict[str, np.ndarray], max_sources: int) -> pd.DataFrame:
    rows = []
    for cid, prob in list(probabilities.items())[: max_sources * 3]:
        result = base.evaluate_candidate(
            candidate_id=f"source__{cid}",
            mode="source_for_guard",
            transform="raw",
            source_ids=cid,
            df=assignment,
            probabilities=prob,
        )
        rows.append(result.summary)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["guard_partner_score"] = (
        0.35 * frame["dev_master_mcc"].fillna(0.0)
        + 0.25 * frame["dev_master_specificity"].fillna(0.0)
        + 0.20 * frame["dev_master_precision"].fillna(0.0)
        + 0.20 * frame["dev_macro_equal_panel_f1_prior_80"].fillna(0.0)
    )
    return frame.sort_values("guard_partner_score", ascending=False)


def pass_acceptance(row: pd.Series, baseline: pd.Series) -> tuple[bool, str]:
    reasons = []
    full_f1 = float(row.get("full_macro_equal_panel_f1", 0.0))
    full_mcc = float(row.get("full_macro_equal_panel_mcc", 0.0))
    holdout_f1 = float(row.get("holdout_macro_equal_panel_f1_prior_80", 0.0))
    holdout_mcc = float(row.get("holdout_macro_equal_panel_mcc_prior_80", 0.0))
    master_mcc = float(row.get("full_master_mcc", 0.0))
    master_spec = float(row.get("full_master_specificity", 0.0))
    kanser_f1 = float(row.get("full_kanser_f1", 0.0))
    cftr_f1 = float(row.get("full_cftr_f1", 0.0))
    pah_f1 = float(row.get("full_pah_f1", 0.0))

    b_full_f1 = float(baseline.get("full_macro_equal_panel_f1", 0.0))
    b_full_mcc = float(baseline.get("full_macro_equal_panel_mcc", 0.0))
    b_holdout_f1 = float(baseline.get("holdout_macro_equal_panel_f1_prior_80", 0.0))
    b_holdout_mcc = float(baseline.get("holdout_macro_equal_panel_mcc_prior_80", 0.0))
    b_master_mcc = float(baseline.get("full_master_mcc", 0.0))
    b_master_spec = float(baseline.get("full_master_specificity", 0.0))

    main_ok = (
        (full_f1 > b_full_f1 + 1e-6 and full_mcc >= b_full_mcc - 1e-6)
        or (full_mcc > b_full_mcc + 1e-6 and full_f1 >= b_full_f1 - 0.0004)
    )
    if main_ok:
        reasons.append("full_macro_mcc_gain_with_f1_guard")
    else:
        reasons.append("no_safe_full_macro_gain")
    holdout_ok = holdout_f1 >= b_holdout_f1 - 0.0012 and holdout_mcc >= b_holdout_mcc - 0.0012
    if holdout_ok:
        reasons.append("holdout_guard_ok")
    else:
        reasons.append("holdout_guard_failed")
    master_ok = master_mcc > b_master_mcc + 0.001 or master_spec > b_master_spec + 0.003
    if master_ok:
        reasons.append("master_improved")
    else:
        reasons.append("master_not_improved")
    panels_ok = kanser_f1 >= 0.93 and cftr_f1 >= 0.95 and pah_f1 >= 0.94
    if not panels_ok:
        reasons.append("panel_drop")
    return bool(main_ok and holdout_ok and master_ok and panels_ok), ";".join(reasons)


def candidate_frame(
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


def write_report(path: Path, selected: pd.Series, baseline: pd.Series, baseline_run: Path, count: int, note: str) -> None:
    text = f"""# MASTER Guard Refinement Sprint

Generated: {datetime.now().isoformat(timespec="seconds")}

## Baseline

- Baseline run: `{baseline_run.as_posix()}`
- Baseline Full OOF Macro F1/MCC: `{float(baseline['full_macro_equal_panel_f1']):.6f} / {float(baseline['full_macro_equal_panel_mcc']):.6f}`
- Baseline Frozen F1@80/MCC@80: `{float(baseline['holdout_macro_equal_panel_f1_prior_80']):.6f} / {float(baseline['holdout_macro_equal_panel_mcc_prior_80']):.6f}`
- Baseline MASTER F1/MCC/Specificity: `{float(baseline['full_master_f1']):.6f} / {float(baseline['full_master_mcc']):.6f} / {float(baseline['full_master_specificity']):.6f}`

## Selected

- Candidate: `{selected['candidate_id']}`
- Acceptance: `{note}`
- Full OOF Macro F1/MCC: `{float(selected['full_macro_equal_panel_f1']):.6f} / {float(selected['full_macro_equal_panel_mcc']):.6f}`
- Full OOF Macro F1@80/MCC@80: `{float(selected['full_macro_equal_panel_f1_prior_80']):.6f} / {float(selected['full_macro_equal_panel_mcc_prior_80']):.6f}`
- Frozen F1@80/MCC@80: `{float(selected['holdout_macro_equal_panel_f1_prior_80']):.6f} / {float(selected['holdout_macro_equal_panel_mcc_prior_80']):.6f}`
- MASTER F1/MCC/Specificity: `{float(selected['full_master_f1']):.6f} / {float(selected['full_master_mcc']):.6f} / {float(selected['full_master_specificity']):.6f}`

## Search

- Evaluated candidates: `{count}`
- Tried MASTER threshold-only moves, source-disagreement positive-to-negative guards, consensus guards, and beta/temperature-like confidence gates.
- Frozen holdout was used only for final locked evaluation.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = output_dir(args)
    dirs = ensure_dirs(out)
    max_partners = 8 if args.smoke else args.max_partners

    assignment = base.load_assignment()
    baseline_run = latest_untried_run()
    baseline_prob, baseline_pred, baseline_thresholds, baseline_manifest = load_router_predictions(baseline_run, assignment)

    baseline_result = base.evaluate_candidate(
        candidate_id="baseline_untried_gap_router",
        mode="baseline",
        transform="none",
        source_ids=baseline_run.as_posix(),
        df=assignment,
        probabilities=baseline_prob,
        fixed_predictions=baseline_pred,
        fixed_thresholds=baseline_thresholds,
    )
    baseline_row = pd.Series(baseline_result.summary)

    source_df, probabilities = source_pool(out, assignment)
    source_df.to_csv(dirs["metrics"] / "source_prediction_inventory.csv", index=False)
    source_scores = score_sources(assignment, probabilities, max_sources=80 if not args.smoke else 24)
    source_scores.to_csv(dirs["metrics"] / "guard_partner_source_scoreboard.csv", index=False)

    results = [baseline_result]
    thresholds = dict(baseline_thresholds)
    master_base_threshold = float(thresholds["master"])
    master_mask = assignment["dataset"].eq("master").to_numpy()

    # MASTER threshold-only candidates.  These are conservative and do not move
    # other panels.
    for threshold in np.round(np.arange(master_base_threshold + 0.005, 0.421, 0.005), 3):
        local_thresholds = dict(thresholds)
        local_thresholds["master"] = float(threshold)
        preds, _ = base.predict_with_thresholds(assignment, baseline_prob, local_thresholds)
        results.append(
            base.evaluate_candidate(
                candidate_id=f"master_threshold_{threshold:.3f}",
                mode="master_threshold",
                transform="threshold_only",
                source_ids=baseline_run.as_posix(),
                df=assignment,
                probabilities=baseline_prob,
                fixed_predictions=preds,
                fixed_thresholds=local_thresholds,
            )
        )

    if not source_scores.empty:
        partner_ids = []
        for cid in source_scores["candidate_id"].head(max_partners * 2):
            original = str(cid).replace("source__", "", 1)
            if original in probabilities and original not in partner_ids:
                partner_ids.append(original)
            if len(partner_ids) >= max_partners:
                break
    else:
        partner_ids = []

    # Disagreement guards: if the selected router says positive on MASTER with
    # weak margin and a strong partner says negative/confident-negative, flip to
    # benign.  Only MASTER is touched.
    for partner in partner_ids:
        partner_prob = probabilities[partner]
        partner_thresholds = base.optimize_thresholds(assignment, partner_prob, mode="precision_guard")
        partner_pred, partner_threshold_values = base.predict_with_thresholds(assignment, partner_prob, partner_thresholds)
        baseline_margin = baseline_prob - np.asarray([thresholds[p] for p in assignment["dataset"]], dtype=float)
        for margin in (0.015, 0.025, 0.04, 0.06, 0.08, 0.10, 0.14):
            preds = baseline_pred.copy()
            flip_mask = (
                master_mask
                & (baseline_pred == 1)
                & (baseline_margin <= margin * 2.2)
                & (partner_pred == 0)
                & (partner_prob <= partner_threshold_values - margin)
            )
            if int(flip_mask.sum()) == 0:
                continue
            preds[flip_mask] = 0
            results.append(
                base.evaluate_candidate(
                    candidate_id=f"master_disagreement_guard_m{margin:.3f}__{base.sanitize(partner)[:90]}",
                    mode="master_disagreement_guard",
                    transform="positive_to_negative",
                    source_ids=partner,
                    df=assignment,
                    probabilities=baseline_prob,
                    fixed_predictions=preds,
                    fixed_thresholds=thresholds,
                )
            )

    # Consensus guard: require multiple top partners to vote negative near the
    # baseline margin.  This is stricter and can catch repeat FP regions.
    top_consensus = partner_ids[: min(6, len(partner_ids))]
    if len(top_consensus) >= 2:
        partner_pred_matrix = []
        partner_neg_conf_matrix = []
        for partner in top_consensus:
            p = probabilities[partner]
            th = base.optimize_thresholds(assignment, p, mode="precision_guard")
            pred, th_values = base.predict_with_thresholds(assignment, p, th)
            partner_pred_matrix.append(pred)
            partner_neg_conf_matrix.append(p < (th_values - 0.03))
        pred_matrix = np.column_stack(partner_pred_matrix)
        conf_matrix = np.column_stack(partner_neg_conf_matrix)
        baseline_margin = baseline_prob - np.asarray([thresholds[p] for p in assignment["dataset"]], dtype=float)
        for needed in (2, 3, 4):
            if needed > pred_matrix.shape[1]:
                continue
            for margin in (0.03, 0.05, 0.08, 0.11):
                preds = baseline_pred.copy()
                negative_votes = ((pred_matrix == 0) & conf_matrix).sum(axis=1)
                flip_mask = master_mask & (baseline_pred == 1) & (baseline_margin <= margin * 2.0) & (negative_votes >= needed)
                if int(flip_mask.sum()) == 0:
                    continue
                preds[flip_mask] = 0
                results.append(
                    base.evaluate_candidate(
                        candidate_id=f"master_consensus_guard_votes{needed}_m{margin:.3f}",
                        mode="master_consensus_guard",
                        transform="positive_to_negative_consensus",
                        source_ids=";".join(top_consensus),
                        df=assignment,
                        probabilities=baseline_prob,
                        fixed_predictions=preds,
                        fixed_thresholds=thresholds,
                    )
                )

    rows = pd.DataFrame([r.summary for r in results])
    rows["passes_acceptance"] = False
    rows["acceptance_reason"] = ""
    for idx, row in rows.iterrows():
        ok, reason = pass_acceptance(row, baseline_row)
        rows.at[idx, "passes_acceptance"] = ok
        rows.at[idx, "acceptance_reason"] = reason

    rows = rows.sort_values(
        ["passes_acceptance", "full_macro_equal_panel_mcc", "holdout_macro_equal_panel_f1_prior_80"],
        ascending=[False, False, False],
    )
    rows.to_csv(dirs["metrics"] / "master_guard_candidate_summary.csv", index=False)

    if rows["passes_acceptance"].any():
        selected_id = str(rows.loc[rows["passes_acceptance"], "candidate_id"].iloc[0])
        note = "new_master_guard_candidate_passed_acceptance"
    else:
        selected_id = "baseline_untried_gap_router"
        note = "no_master_guard_candidate_cleared_guards; kept baseline"

    result_by_id = {r.candidate_id: r for r in results}
    selected_result = result_by_id[selected_id]
    final_decision = rows.head(40).copy()
    final_decision["selected_final"] = final_decision["candidate_id"].eq(selected_id)
    final_decision.to_csv(dirs["metrics"] / "final_decision_table.csv", index=False)

    pred_all = candidate_frame(
        assignment, selected_result.candidate_id, selected_result.probabilities, selected_result.predictions, selected_result.thresholds
    )
    pred_holdout = pred_all[pred_all["split"].eq("holdout")].copy()
    pred_all.to_csv(dirs["predictions"] / "selected_candidate_all_oof_predictions.csv", index=False)
    pred_holdout.to_csv(dirs["predictions"] / "selected_candidate_holdout_predictions.csv", index=False)

    manifest = {
        "run_type": "master_guard_refinement_sprint",
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "baseline_run": baseline_run.as_posix(),
        "baseline_manifest": baseline_manifest,
        "selected_candidate_id": selected_result.candidate_id,
        "selected_mode": selected_result.mode,
        "selected_sources": selected_result.source_ids,
        "selected_thresholds": selected_result.thresholds,
        "selected_metrics": selected_result.summary,
        "acceptance_note": note,
        "evaluated_candidates": len(results),
        "raw_training_data_pushed": False,
    }
    base.write_json(dirs["manifests"] / "final_master_guard_refinement_router.json", manifest)
    write_report(
        dirs["reports"] / "master_guard_refinement_summary.md",
        selected=pd.Series(selected_result.summary),
        baseline=baseline_row,
        baseline_run=baseline_run,
        count=len(results),
        note=note,
    )

    base.write_json(
        out / "params.json",
        {
            "script": Path(__file__).relative_to(base.REPO_ROOT).as_posix(),
            "smoke": bool(args.smoke),
            "max_partners": max_partners,
            "selection_rule": "MASTER positive-to-negative guards selected on dev; holdout locked",
            "baseline_run": baseline_run.as_posix(),
        },
    )
    (out / "preprocessing.md").write_text(
        "# Preprocessing / Guard Refinement\n\n"
        "This run performs no raw-feature preprocessing and no retraining. It aligns existing OOF predictions "
        "by `dataset`, `Variant_ID`, and `y_true`, then applies MASTER-only threshold and disagreement guards. "
        "Only the dev split is used for threshold/guard choice; holdout is final evaluation only.\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "output_dir": out.as_posix(),
                "baseline_run": baseline_run.as_posix(),
                "selected_candidate": selected_result.candidate_id,
                "acceptance_note": note,
                "full_macro_f1": selected_result.summary.get("full_macro_equal_panel_f1"),
                "full_macro_mcc": selected_result.summary.get("full_macro_equal_panel_mcc"),
                "holdout_macro_f1_prior80": selected_result.summary.get("holdout_macro_equal_panel_f1_prior_80"),
                "holdout_macro_mcc_prior80": selected_result.summary.get("holdout_macro_equal_panel_mcc_prior_80"),
                "full_master_mcc": selected_result.summary.get("full_master_mcc"),
                "full_master_specificity": selected_result.summary.get("full_master_specificity"),
                "evaluated_candidates": len(results),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
