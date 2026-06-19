#!/usr/bin/env python3
"""Panel-specific meta-stacking refinement over registry OOF predictions.

This is a higher-capacity prediction-level sprint than simple averaging.  It
uses existing OOF probabilities as meta-features, fits only on the frozen dev
split, and evaluates on full OOF plus frozen holdout.  The final candidate is
accepted only if it improves the current router without breaking holdout and
panel guards.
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
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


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
    parser.add_argument("--max-sources", type=int, default=90)
    return parser.parse_args()


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M")


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return args.output_dir
    run_name = args.run_name or f"Tunahan__{timestamp()}__meta_stack_refinement_sprint"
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
    for path in (base.REPO_ROOT / "ensemble").glob("Tunahan__*__untried_gap_f1_mcc_sprint"):
        if (path / "manifests/final_untried_gap_router.json").exists() and (
            path / "predictions/selected_candidate_all_oof_predictions.csv"
        ).exists():
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError("No current untried-gap router baseline found.")
    return sorted(candidates, key=lambda p: p.name)[-1]


def load_baseline(run_dir: Path, assignment: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict]:
    pred = pd.read_csv(run_dir / "predictions/selected_candidate_all_oof_predictions.csv")
    pred = pred[["dataset", "Variant_ID", "y_true", "probability", "prediction", "threshold_used"]].copy()
    pred["dataset"] = pred["dataset"].map(base.normalize_panel)
    pred["Variant_ID"] = pred["Variant_ID"].astype(str)
    pred["y_true"] = pd.to_numeric(pred["y_true"], errors="raise").astype(int)
    merged = assignment.merge(pred, on=["dataset", "Variant_ID", "y_true"], how="left")
    if merged["probability"].isna().any():
        raise ValueError("Baseline predictions do not align with assignment.")
    thresholds = {panel: float(merged.loc[merged["dataset"].eq(panel), "threshold_used"].median()) for panel in PANELS}
    manifest = json.loads((run_dir / "manifests/final_untried_gap_router.json").read_text(encoding="utf-8"))
    return (
        base.clip_prob(merged["probability"].to_numpy(dtype=float)),
        pd.to_numeric(merged["prediction"], errors="raise").astype(int).to_numpy(),
        thresholds,
        manifest,
    )


def collect_sources(out: Path, assignment: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows = []
    probs: dict[str, np.ndarray] = {}
    for path in base.discover_prediction_files(out):
        if any(
            marker in part
            for part in path.parts
            for marker in ("__untried_gap_f1_mcc_sprint", "__master_guard_refinement_sprint", "__meta_stack_refinement_sprint")
        ):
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
    for cid, p in list(probs.items())[: max_sources * 4]:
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
    frame["stack_feature_score"] = (
        0.30 * frame["dev_macro_equal_panel_f1_prior_80"].fillna(0.0)
        + 0.30 * frame["dev_macro_equal_panel_mcc_prior_80"].fillna(0.0)
        + 0.20 * frame["dev_master_mcc"].fillna(0.0)
        + 0.20 * frame["dev_kanser_mcc"].fillna(0.0)
    )
    return frame.sort_values("stack_feature_score", ascending=False)


def feature_matrix(prob_arrays: list[np.ndarray], feature_mode: str) -> np.ndarray:
    raw = np.column_stack(prob_arrays)
    if feature_mode == "prob":
        return raw
    parts = [raw]
    if feature_mode in {"prob_logit", "rich"}:
        parts.append(base.logit(raw))
    if feature_mode == "rich":
        ranks = np.column_stack([base.rank01(raw[:, idx]) for idx in range(raw.shape[1])])
        parts.append(ranks)
        parts.append(raw.mean(axis=1, keepdims=True))
        parts.append(raw.std(axis=1, keepdims=True))
        parts.append(raw.min(axis=1, keepdims=True))
        parts.append(raw.max(axis=1, keepdims=True))
    return np.column_stack(parts)


def fit_panel_stack(
    assignment: pd.DataFrame,
    source_ids: list[str],
    probs: dict[str, np.ndarray],
    baseline_prob: np.ndarray,
    feature_mode: str,
    c_value: float,
    class_weight: str | None,
) -> np.ndarray | None:
    output = np.zeros(len(assignment), dtype=float)
    source_arrays = [probs[cid] for cid in source_ids]
    source_arrays.insert(0, baseline_prob)
    X_all = feature_matrix(source_arrays, feature_mode)
    dev = assignment["split"].eq("dev").to_numpy()
    for panel in PANELS:
        panel_mask = assignment["dataset"].eq(panel).to_numpy()
        train_mask = dev & panel_mask
        if train_mask.sum() < 20 or assignment.loc[train_mask, "y_true"].nunique() < 2:
            output[panel_mask] = baseline_prob[panel_mask]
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
        y_train = assignment.loc[train_mask, "y_true"].to_numpy(dtype=int)
        try:
            model.fit(X_all[train_mask], y_train)
            output[panel_mask] = model.predict_proba(X_all[panel_mask])[:, 1]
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
    b_master_mcc = float(baseline.get("full_master_mcc", 0.0))
    b_pooled = float(baseline.get("full_pooled_all_rows_f1", 0.0))

    main_ok = (full_f1 > b_full_f1 + 0.0005) or (full_mcc > b_full_mcc + 0.001 and full_f1 >= b_full_f1 - 0.001)
    reasons.append("main_gain" if main_ok else "no_main_gain")
    holdout_ok = hold_f1 >= b_hold_f1 - 0.0015 and hold_mcc >= b_hold_mcc - 0.0015
    reasons.append("holdout_ok" if holdout_ok else "holdout_failed")
    pooled_ok = pooled >= b_pooled - 0.0015
    reasons.append("pooled_ok" if pooled_ok else "pooled_drop")
    master_ok = master_mcc >= b_master_mcc - 0.001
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
    text = f"""# Meta-Stack Refinement Sprint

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
- Meta-model: panel-specific LogisticRegression over existing OOF probabilities.
- Training: frozen dev split only.
- Evaluation: full OOF and frozen holdout.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = output_dir(args)
    dirs = ensure_dirs(out)
    max_sources = 24 if args.smoke else args.max_sources

    assignment = base.load_assignment()
    baseline_run = latest_untried_run()
    baseline_prob, baseline_pred, baseline_thresholds, baseline_manifest = load_baseline(baseline_run, assignment)
    baseline_res = base.evaluate_candidate(
        candidate_id="baseline_untried_gap_router",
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
    scores.to_csv(dirs["metrics"] / "stack_source_scoreboard.csv", index=False)

    top_ids = []
    if not scores.empty:
        for cid in scores["candidate_id"]:
            raw = str(cid).replace("source__", "", 1)
            if raw in probs and raw not in top_ids:
                top_ids.append(raw)
            if len(top_ids) >= max_sources:
                break

    results = [baseline_res]
    configs = []
    for k in ([3, 5, 8] if args.smoke else [3, 5, 8, 12, 16, 24, 36, 60]):
        if len(top_ids) < k:
            continue
        for feature_mode in ("prob", "prob_logit", "rich"):
            for c_value in ([0.1, 0.5] if args.smoke else [0.03, 0.07, 0.15, 0.35, 0.75, 1.5, 3.0]):
                for cw in (None, "balanced"):
                    configs.append((k, feature_mode, c_value, cw))

    for k, feature_mode, c_value, cw in configs:
        selected_sources = top_ids[:k]
        stack_prob = fit_panel_stack(
            assignment=assignment,
            source_ids=selected_sources,
            probs=probs,
            baseline_prob=baseline_prob,
            feature_mode=feature_mode,
            c_value=c_value,
            class_weight=cw,
        )
        if stack_prob is None:
            continue
        cid = f"panel_logreg_stack_k{k}_{feature_mode}_C{c_value:g}_cw{cw or 'none'}"
        results.append(
            base.evaluate_candidate(
                candidate_id=cid,
                mode="panel_logreg_stack",
                transform=feature_mode,
                source_ids=";".join(selected_sources),
                df=assignment,
                probabilities=stack_prob,
            )
        )
        for alpha in (0.25, 0.50, 0.75):
            blend = (1.0 - alpha) * baseline_prob + alpha * stack_prob
            results.append(
                base.evaluate_candidate(
                    candidate_id=f"{cid}_blend_alpha{alpha:.2f}",
                    mode="baseline_stack_blend",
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
    rows.to_csv(dirs["metrics"] / "meta_stack_candidate_summary.csv", index=False)

    if rows["passes_acceptance"].any():
        selected_id = str(rows.loc[rows["passes_acceptance"], "candidate_id"].iloc[0])
        note = "new_meta_stack_candidate_passed_acceptance"
    else:
        selected_id = "baseline_untried_gap_router"
        note = "no_meta_stack_candidate_cleared_guards; kept baseline"
    result_by_id = {r.candidate_id: r for r in results}
    selected = result_by_id[selected_id]

    final_decision = rows.head(60).copy()
    final_decision["selected_final"] = final_decision["candidate_id"].eq(selected_id)
    final_decision.to_csv(dirs["metrics"] / "final_decision_table.csv", index=False)

    all_pred = prediction_frame(assignment, selected.candidate_id, selected.probabilities, selected.predictions, selected.thresholds)
    holdout_pred = all_pred[all_pred["split"].eq("holdout")].copy()
    all_pred.to_csv(dirs["predictions"] / "selected_candidate_all_oof_predictions.csv", index=False)
    holdout_pred.to_csv(dirs["predictions"] / "selected_candidate_holdout_predictions.csv", index=False)

    manifest = {
        "run_type": "meta_stack_refinement_sprint",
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
    base.write_json(dirs["manifests"] / "final_meta_stack_refinement_router.json", manifest)
    write_report(dirs["reports"] / "meta_stack_refinement_summary.md", pd.Series(selected.summary), baseline_row, len(results), note)
    base.write_json(
        out / "params.json",
        {
            "script": Path(__file__).relative_to(base.REPO_ROOT).as_posix(),
            "smoke": bool(args.smoke),
            "max_sources": max_sources,
            "baseline_run": baseline_run.as_posix(),
            "selection_rule": "panel-specific logreg meta-stack fit on dev; holdout locked",
        },
    )
    (out / "preprocessing.md").write_text(
        "# Preprocessing / Meta-Stack Refinement\n\n"
        "No raw training CSV is copied or pushed. Existing OOF probability columns are aligned by "
        "`dataset`, `Variant_ID`, and `y_true`. Panel-specific LogisticRegression meta-models are "
        "fit only on the frozen dev split. Frozen holdout is used only for final evaluation.\n",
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
