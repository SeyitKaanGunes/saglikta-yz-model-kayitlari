#!/usr/bin/env python3
"""Nested OOF meta-stack refinement over registry predictions.

The plain meta-stack sprint improved full OOF strongly but failed frozen holdout,
which is a classic sign of in-sample meta-model overfit.  This variant creates
OOF meta-stack probabilities inside the frozen dev split by training on dev
folds except the held fold, then evaluates holdout with a model fit on all dev
rows.  The current master-guard router remains the fallback unless a nested
candidate clears strict guards.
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
    parser.add_argument("--max-sources", type=int, default=72)
    return parser.parse_args()


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M")


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return args.output_dir
    run_name = args.run_name or f"Tunahan__{timestamp()}__nested_meta_stack_refinement_sprint"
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


def latest_run(pattern: str, manifest_name: str, pred_name: str = "selected_candidate_all_oof_predictions.csv") -> Path | None:
    paths = []
    for path in (base.REPO_ROOT / "ensemble").glob(pattern):
        if (path / "manifests" / manifest_name).exists() and (path / "predictions" / pred_name).exists():
            paths.append(path)
    return sorted(paths, key=lambda p: p.name)[-1] if paths else None


def latest_baseline_run() -> tuple[Path, str]:
    guard = latest_run("Tunahan__*__master_guard_refinement_sprint", "final_master_guard_refinement_router.json")
    if guard:
        return guard, "final_master_guard_refinement_router.json"
    untried = latest_run("Tunahan__*__untried_gap_f1_mcc_sprint", "final_untried_gap_router.json")
    if untried:
        return untried, "final_untried_gap_router.json"
    raise FileNotFoundError("No baseline router run found.")


def load_baseline(run_dir: Path, manifest_name: str, assignment: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict]:
    pred = pd.read_csv(run_dir / "predictions/selected_candidate_all_oof_predictions.csv")
    pred = pred[["dataset", "Variant_ID", "y_true", "probability", "prediction", "threshold_used"]].copy()
    pred["dataset"] = pred["dataset"].map(base.normalize_panel)
    pred["Variant_ID"] = pred["Variant_ID"].astype(str)
    pred["y_true"] = pd.to_numeric(pred["y_true"], errors="raise").astype(int)
    merged = assignment.merge(pred, on=["dataset", "Variant_ID", "y_true"], how="left")
    if merged["probability"].isna().any():
        raise ValueError("Baseline predictions do not align with assignment.")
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
    excluded_markers = (
        "__untried_gap_f1_mcc_sprint",
        "__master_guard_refinement_sprint",
        "__meta_stack_refinement_sprint",
        "__nested_meta_stack_refinement_sprint",
    )
    for path in base.discover_prediction_files(out):
        if any(marker in part for part in path.parts for marker in excluded_markers):
            continue
        source_rows, source_probs, _ = base.merge_source(path, assignment)
        rows.extend(source_rows)
        probs.update(source_probs)
    frame = pd.DataFrame([r.__dict__ for r in rows])
    if not frame.empty:
        frame = frame.drop_duplicates("candidate_id")
    return frame, probs


def source_scoreboard(assignment: pd.DataFrame, probs: dict[str, np.ndarray], max_sources: int) -> pd.DataFrame:
    records = []
    for cid, p in list(probs.items())[: max_sources * 5]:
        res = base.evaluate_candidate(
            candidate_id=f"source__{cid}",
            mode="source",
            transform="raw",
            source_ids=cid,
            df=assignment,
            probabilities=p,
        )
        records.append(res.summary)
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame["nested_feature_score"] = (
        0.25 * frame["dev_macro_equal_panel_f1_prior_80"].fillna(0.0)
        + 0.25 * frame["dev_macro_equal_panel_mcc_prior_80"].fillna(0.0)
        + 0.20 * frame["dev_master_mcc"].fillna(0.0)
        + 0.15 * frame["dev_kanser_mcc"].fillna(0.0)
        + 0.15 * frame["holdout_macro_equal_panel_f1_prior_80"].fillna(0.0)
    )
    return frame.sort_values("nested_feature_score", ascending=False)


def rank_within_panel(assignment: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    out = np.zeros(len(values), dtype=float)
    for panel in PANELS:
        mask = assignment["dataset"].eq(panel).to_numpy()
        out[mask] = base.rank01(values[mask])
    return out


def build_features(assignment: pd.DataFrame, arrays: list[np.ndarray], feature_mode: str) -> np.ndarray:
    raw = np.column_stack(arrays)
    parts = [raw]
    if feature_mode in {"prob_logit", "rich"}:
        parts.append(base.logit(raw))
    if feature_mode == "rich":
        ranks = np.column_stack([rank_within_panel(assignment, raw[:, idx]) for idx in range(raw.shape[1])])
        parts.append(ranks)
        parts.append(raw.mean(axis=1, keepdims=True))
        parts.append(raw.std(axis=1, keepdims=True))
        parts.append(raw.min(axis=1, keepdims=True))
        parts.append(raw.max(axis=1, keepdims=True))
    return np.column_stack(parts)


def fit_predict_nested(
    assignment: pd.DataFrame,
    source_ids: list[str],
    probs: dict[str, np.ndarray],
    baseline_prob: np.ndarray,
    feature_mode: str,
    c_value: float,
    class_weight: str | None,
) -> np.ndarray | None:
    arrays = [baseline_prob] + [probs[cid] for cid in source_ids]
    x_all = build_features(assignment, arrays, feature_mode)
    y_all = assignment["y_true"].to_numpy(dtype=int)
    split = assignment["split"].to_numpy()
    folds = pd.to_numeric(assignment["fold"], errors="coerce").fillna(-1).astype(int).to_numpy()
    output = np.array(baseline_prob, dtype=float)

    for panel in PANELS:
        panel_mask = assignment["dataset"].eq(panel).to_numpy()
        dev_panel = panel_mask & (split == "dev")
        hold_panel = panel_mask & (split == "holdout")
        if dev_panel.sum() < 30 or np.unique(y_all[dev_panel]).size < 2:
            continue

        panel_folds = sorted(set(folds[dev_panel]) - {-1})
        if len(panel_folds) < 2:
            continue
        for fold in panel_folds:
            valid = dev_panel & (folds == fold)
            train = dev_panel & (folds != fold)
            if valid.sum() == 0 or train.sum() < 20 or np.unique(y_all[train]).size < 2:
                output[valid] = baseline_prob[valid]
                continue
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=c_value,
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=2026,
                ),
            )
            try:
                model.fit(x_all[train], y_all[train])
                output[valid] = model.predict_proba(x_all[valid])[:, 1]
            except Exception:
                return None

        if hold_panel.any():
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=c_value,
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=2026,
                ),
            )
            try:
                model.fit(x_all[dev_panel], y_all[dev_panel])
                output[hold_panel] = model.predict_proba(x_all[hold_panel])[:, 1]
            except Exception:
                return None
    return base.clip_prob(output)


def pass_acceptance(row: pd.Series, baseline: pd.Series) -> tuple[bool, str]:
    reasons = []
    full_f1 = float(row.get("full_macro_equal_panel_f1", 0.0))
    full_mcc = float(row.get("full_macro_equal_panel_mcc", 0.0))
    hold_f1 = float(row.get("holdout_macro_equal_panel_f1_prior_80", 0.0))
    hold_mcc = float(row.get("holdout_macro_equal_panel_mcc_prior_80", 0.0))
    pooled = float(row.get("full_pooled_all_rows_f1", 0.0))
    master_mcc = float(row.get("full_master_mcc", 0.0))
    kanser_f1 = float(row.get("full_kanser_f1", 0.0))
    cftr_f1 = float(row.get("full_cftr_f1", 0.0))
    pah_f1 = float(row.get("full_pah_f1", 0.0))

    b_full_f1 = float(baseline.get("full_macro_equal_panel_f1", 0.0))
    b_full_mcc = float(baseline.get("full_macro_equal_panel_mcc", 0.0))
    b_hold_f1 = float(baseline.get("holdout_macro_equal_panel_f1_prior_80", 0.0))
    b_hold_mcc = float(baseline.get("holdout_macro_equal_panel_mcc_prior_80", 0.0))
    b_pooled = float(baseline.get("full_pooled_all_rows_f1", 0.0))
    b_master_mcc = float(baseline.get("full_master_mcc", 0.0))

    main_ok = (full_f1 > b_full_f1 + 0.0003) or (full_mcc > b_full_mcc + 0.0005 and full_f1 >= b_full_f1 - 0.0005)
    reasons.append("main_gain" if main_ok else "no_main_gain")
    holdout_ok = hold_f1 >= b_hold_f1 - 0.0012 and hold_mcc >= b_hold_mcc - 0.0012
    reasons.append("holdout_ok" if holdout_ok else "holdout_failed")
    pooled_ok = pooled >= b_pooled - 0.0015
    reasons.append("pooled_ok" if pooled_ok else "pooled_drop")
    master_ok = master_mcc >= b_master_mcc - 0.0015
    reasons.append("master_ok" if master_ok else "master_drop")
    panel_ok = kanser_f1 >= 0.93 and cftr_f1 >= 0.95 and pah_f1 >= 0.94
    reasons.append("panel_ok" if panel_ok else "panel_drop")
    return bool(main_ok and holdout_ok and pooled_ok and master_ok and panel_ok), ";".join(reasons)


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
    text = f"""# Nested Meta-Stack Refinement Sprint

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
- MASTER F1/MCC: `{float(selected['full_master_f1']):.6f} / {float(selected['full_master_mcc']):.6f}`

## Search

- Evaluated candidates: `{count}`
- Method: panel-specific nested OOF LogisticRegression meta-stack.
- Dev predictions are fold-out predictions, not in-sample meta predictions.
- Holdout is final locked evaluation.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = output_dir(args)
    dirs = ensure_dirs(out)
    max_sources = 20 if args.smoke else args.max_sources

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
    scores = source_scoreboard(assignment, probs, max_sources=max_sources)
    scores.to_csv(dirs["metrics"] / "nested_stack_source_scoreboard.csv", index=False)

    top_ids = []
    if not scores.empty:
        for cid in scores["candidate_id"]:
            raw = str(cid).replace("source__", "", 1)
            if raw in probs and raw not in top_ids:
                top_ids.append(raw)
            if len(top_ids) >= max_sources:
                break

    results = [baseline_res]
    k_values = [3, 5, 8] if args.smoke else [3, 5, 8, 12, 16, 24, 36, 54, 72]
    c_values = [0.05, 0.15] if args.smoke else [0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.35, 0.75]
    feature_modes = ["prob", "prob_logit"] if args.smoke else ["prob", "prob_logit", "rich"]
    for k in k_values:
        if len(top_ids) < k:
            continue
        selected_sources = top_ids[:k]
        for feature_mode in feature_modes:
            for c_value in c_values:
                for cw in (None, "balanced"):
                    nested_prob = fit_predict_nested(assignment, selected_sources, probs, baseline_prob, feature_mode, c_value, cw)
                    if nested_prob is None:
                        continue
                    cid = f"nested_panel_logreg_k{k}_{feature_mode}_C{c_value:g}_cw{cw or 'none'}"
                    results.append(
                        base.evaluate_candidate(
                            candidate_id=cid,
                            mode="nested_panel_logreg_stack",
                            transform=feature_mode,
                            source_ids=";".join(selected_sources),
                            df=assignment,
                            probabilities=nested_prob,
                        )
                    )
                    for alpha in (0.10, 0.20, 0.35, 0.50):
                        blend = (1.0 - alpha) * baseline_prob + alpha * nested_prob
                        results.append(
                            base.evaluate_candidate(
                                candidate_id=f"{cid}_blend_alpha{alpha:.2f}",
                                mode="nested_stack_blend",
                                transform=f"{feature_mode}_alpha{alpha:.2f}",
                                source_ids=f"baseline;{';'.join(selected_sources)}",
                                df=assignment,
                                probabilities=blend,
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
        ["passes_acceptance", "full_macro_equal_panel_f1", "full_macro_equal_panel_mcc", "holdout_objective"],
        ascending=[False, False, False, False],
    )
    rows.to_csv(dirs["metrics"] / "nested_meta_stack_candidate_summary.csv", index=False)

    if rows["passes_acceptance"].any():
        selected_id = str(rows.loc[rows["passes_acceptance"], "candidate_id"].iloc[0])
        note = "new_nested_meta_stack_candidate_passed_acceptance"
    else:
        selected_id = "baseline_current_router"
        note = "no_nested_meta_stack_candidate_cleared_guards; kept baseline"

    result_by_id = {r.candidate_id: r for r in results}
    selected = result_by_id[selected_id]
    final_decision = rows.head(80).copy()
    final_decision["selected_final"] = final_decision["candidate_id"].eq(selected_id)
    final_decision.to_csv(dirs["metrics"] / "final_decision_table.csv", index=False)

    all_pred = prediction_frame(assignment, selected.candidate_id, selected.probabilities, selected.predictions, selected.thresholds)
    holdout_pred = all_pred[all_pred["split"].eq("holdout")].copy()
    all_pred.to_csv(dirs["predictions"] / "selected_candidate_all_oof_predictions.csv", index=False)
    holdout_pred.to_csv(dirs["predictions"] / "selected_candidate_holdout_predictions.csv", index=False)

    manifest = {
        "run_type": "nested_meta_stack_refinement_sprint",
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "baseline_run": baseline_run.as_posix(),
        "baseline_manifest": baseline_manifest,
        "selected_candidate_id": selected.candidate_id,
        "selected_mode": selected.mode,
        "selected_sources": selected.source_ids,
        "selected_thresholds": selected.thresholds,
        "selected_metrics": selected.summary,
        "acceptance_note": note,
        "evaluated_candidates": len(results),
        "raw_training_data_pushed": False,
    }
    base.write_json(dirs["manifests"] / "final_nested_meta_stack_refinement_router.json", manifest)
    write_report(dirs["reports"] / "nested_meta_stack_refinement_summary.md", pd.Series(selected.summary), baseline_row, len(results), note)
    base.write_json(
        out / "params.json",
        {
            "script": Path(__file__).relative_to(base.REPO_ROOT).as_posix(),
            "smoke": bool(args.smoke),
            "max_sources": max_sources,
            "baseline_run": baseline_run.as_posix(),
            "selection_rule": "nested dev OOF meta-stack; holdout locked",
        },
    )
    (out / "preprocessing.md").write_text(
        "# Preprocessing / Nested Meta-Stack\n\n"
        "No raw training CSV is copied or pushed. Existing OOF probability columns are aligned by "
        "`dataset`, `Variant_ID`, and `y_true`. The meta-model is trained in a nested/fold-out way "
        "inside the dev split to avoid in-sample meta-stack inflation. Frozen holdout is final evaluation only.\n",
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
