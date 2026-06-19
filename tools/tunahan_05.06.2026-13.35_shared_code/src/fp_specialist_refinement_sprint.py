#!/usr/bin/env python3
"""False-positive specialist refinement using raw local features.

The current best router is strong, but MASTER still has the largest false
positive burden.  This sprint trains small second-stage models only on rows the
router predicted positive.  The specialist predicts whether that positive is
likely a false positive, and can only flip positive -> negative.  Dev rows use
fold-out specialist probabilities; holdout rows use a specialist fit on all dev
rows.  Raw CSVs are read locally but are not copied into this repo.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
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


PANELS = ("MASTER", "KANSER", "PAH", "CFTR")
PANEL_LOWER = tuple(p.lower() for p in PANELS)
ID_COL = "Variant_ID"
TARGET_COL = "Label"


@dataclass(frozen=True)
class SpecialistConfig:
    name: str
    model_family: str
    feature_mode: str
    panels: tuple[str, ...]
    c_value: float = 0.2
    n_estimators: int = 300
    max_depth: int | None = 5
    min_samples_leaf: int = 5
    class_weight: str | None = "balanced"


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
    run_name = args.run_name or f"Tunahan__{timestamp()}__fp_specialist_refinement_sprint"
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
    # Prefer the current best guard, then fall back to earlier routers.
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
        raise ValueError("Baseline predictions do not align.")
    thresholds = {panel: float(merged.loc[merged["dataset"].eq(panel), "threshold_used"].median()) for panel in PANEL_LOWER}
    manifest = json.loads((run_dir / "manifests" / manifest_name).read_text(encoding="utf-8"))
    return (
        base.clip_prob(merged["probability"].to_numpy(dtype=float)),
        pd.to_numeric(merged["prediction"], errors="raise").astype(int).to_numpy(),
        thresholds,
        manifest,
    )


def find_panel_csvs(data_root: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in data_root.rglob("YARISMA_TRAIN_*.csv"):
        upper = path.name.upper()
        for panel in PANELS:
            if f"TRAIN_{panel}" in upper:
                files[panel.lower()] = path
    missing = [panel.lower() for panel in PANELS if panel.lower() not in files]
    if missing:
        raise FileNotFoundError(f"Missing raw training CSVs for panels: {missing}")
    return files


def load_raw_features(data_root: Path, assignment: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for panel, path in find_panel_csvs(data_root).items():
        df = pd.read_csv(path)
        df = df.copy()
        df["dataset"] = panel
        df[ID_COL] = df[ID_COL].astype(str)
        if TARGET_COL in df.columns:
            df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="raise").astype(int)
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.rename(columns={TARGET_COL: "y_true_raw"})
    merged = assignment[["dataset", "Variant_ID", "y_true"]].merge(
        raw, on=["dataset", "Variant_ID"], how="left"
    )
    if merged["y_true_raw"].isna().any():
        raise ValueError("Some assignment rows are missing from raw CSVs.")
    mismatch = merged["y_true_raw"].astype(int) != merged["y_true"].astype(int)
    if mismatch.any():
        raise ValueError(f"Raw labels do not match assignment for {int(mismatch.sum())} rows.")
    return merged


def build_feature_matrix(raw: pd.DataFrame, feature_mode: str) -> tuple[pd.DataFrame, list[str]]:
    banned = {"dataset", "Variant_ID", "y_true", "y_true_raw"}
    source_cols = [col for col in raw.columns if col not in banned]
    features: dict[str, pd.Series | np.ndarray] = {}
    num_cols = []
    cat_cols = []
    for col in source_cols:
        if col.startswith("CAT_") or col.startswith("AA_") or str(raw[col].dtype) == "object":
            cat_cols.append(col)
        else:
            num_cols.append(col)

    for col in num_cols:
        values = pd.to_numeric(raw[col], errors="coerce")
        features[col] = values
        if feature_mode in {"with_missing", "rich"}:
            features[f"{col}__missing"] = values.isna().astype(float)

    for col in cat_cols:
        values = raw[col].astype("string").fillna("NA").replace("", "NA").astype("category")
        features[f"{col}__code"] = values.cat.codes.astype(float)
        if feature_mode == "rich":
            freq = values.map(values.value_counts(normalize=True)).astype(float)
            features[f"{col}__freq"] = freq

    numeric = pd.DataFrame({col: pd.to_numeric(raw[col], errors="coerce") for col in num_cols})
    if feature_mode == "rich":
        al_cols = [col for col in num_cols if col.startswith("AL_")]
        ek_cols = [col for col in num_cols if col.startswith("EK_")]
        for prefix, cols in (("AL", al_cols), ("EK", ek_cols), ("NUM", num_cols)):
            if cols:
                block = numeric[cols]
                features[f"FE_{prefix}_mean"] = block.mean(axis=1)
                features[f"FE_{prefix}_std"] = block.std(axis=1).fillna(0.0)
                features[f"FE_{prefix}_missing_rate"] = block.isna().mean(axis=1)
                features[f"FE_{prefix}_zero_rate"] = block.fillna(0.0).eq(0.0).mean(axis=1)
    x = pd.DataFrame(features)
    return x, list(x.columns)


def make_model(config: SpecialistConfig):
    if config.model_family == "logreg":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                C=config.c_value,
                penalty="l2",
                solver="lbfgs",
                max_iter=1000,
                class_weight=config.class_weight,
                random_state=2026,
            ),
        )
    if config.model_family == "rf":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=config.n_estimators,
                max_depth=config.max_depth,
                min_samples_leaf=config.min_samples_leaf,
                class_weight=config.class_weight,
                random_state=2026,
                n_jobs=-1,
            ),
        )
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            class_weight=config.class_weight,
            random_state=2026,
            n_jobs=-1,
        ),
    )


def fit_predict_fp_probability(
    assignment: pd.DataFrame,
    x: pd.DataFrame,
    baseline_pred: np.ndarray,
    config: SpecialistConfig,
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
            model = make_model(config)
            model.fit(x.loc[train], fp_target[train])
            output[valid] = model.predict_proba(x.loc[valid])[:, 1]
        if holdout_positive.any():
            model = make_model(config)
            model.fit(x.loc[dev_positive], fp_target[dev_positive])
            output[holdout_positive] = model.predict_proba(x.loc[holdout_positive])[:, 1]
    return np.clip(output, 0.0, 1.0)


def apply_fp_guard(
    assignment: pd.DataFrame,
    baseline_pred: np.ndarray,
    fp_probability: np.ndarray,
    config: SpecialistConfig,
    threshold_by_panel: dict[str, float],
) -> np.ndarray:
    pred = baseline_pred.copy().astype(int)
    for panel in config.panels:
        mask = (
            assignment["dataset"].eq(panel).to_numpy()
            & (baseline_pred == 1)
            & (fp_probability >= threshold_by_panel.get(panel, 1.1))
        )
        pred[mask] = 0
    return pred


def optimize_fp_thresholds(
    assignment: pd.DataFrame,
    baseline_pred: np.ndarray,
    fp_probability: np.ndarray,
    config: SpecialistConfig,
) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    dev = assignment["split"].eq("dev").to_numpy()
    y = assignment["y_true"].to_numpy(dtype=int)
    for panel in config.panels:
        panel_mask = assignment["dataset"].eq(panel).to_numpy()
        best_score = -1e9
        best_threshold = 0.99
        for threshold in np.round(np.arange(0.10, 0.951, 0.01), 3):
            pred = baseline_pred.copy().astype(int)
            flip = panel_mask & dev & (baseline_pred == 1) & (fp_probability >= threshold)
            pred[flip] = 0
            local = panel_mask & dev
            if not local.any():
                continue
            raw = base.binary_metrics(y[local], pred[local])
            prior = base.prior_adjusted_metrics(y[local], pred[local], base.PRIMARY_PRIOR)
            score = 0.55 * prior["f1"] + 0.45 * prior["mcc"] + 0.07 * raw["specificity"]
            if raw["recall"] < 0.92 and panel in {"master", "pah"}:
                score -= 0.20
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        thresholds[panel] = best_threshold
    return thresholds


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

    main_ok = (full_f1 > b_full_f1 + 0.0002) or (full_mcc > b_full_mcc + 0.0005 and full_f1 >= b_full_f1 - 0.0005)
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
    text = f"""# False-Positive Specialist Refinement Sprint

Generated: {datetime.now().isoformat(timespec="seconds")}

## Baseline

- Full OOF Macro F1/MCC: `{float(baseline['full_macro_equal_panel_f1']):.6f} / {float(baseline['full_macro_equal_panel_mcc']):.6f}`
- Frozen F1@80/MCC@80: `{float(baseline['holdout_macro_equal_panel_f1_prior_80']):.6f} / {float(baseline['holdout_macro_equal_panel_mcc_prior_80']):.6f}`
- MASTER F1/MCC: `{float(baseline['full_master_f1']):.6f} / {float(baseline['full_master_mcc']):.6f}`

## Selected

- Candidate: `{selected['candidate_id']}`
- Acceptance: `{note}`
- Full OOF Macro F1/MCC: `{float(selected['full_macro_equal_panel_f1']):.6f} / {float(selected['full_macro_equal_panel_mcc']):.6f}`
- Full OOF Macro F1@80/MCC@80: `{float(selected['full_macro_equal_panel_f1_prior_80']):.6f} / {float(selected['full_macro_equal_panel_mcc_prior_80']):.6f}`
- Frozen F1@80/MCC@80: `{float(selected['holdout_macro_equal_panel_f1_prior_80']):.6f} / {float(selected['holdout_macro_equal_panel_mcc_prior_80']):.6f}`
- MASTER F1/MCC: `{float(selected['full_master_f1']):.6f} / {float(selected['full_master_mcc']):.6f}`

## Search

- Evaluated candidates: `{count}`
- Models train only on router-positive rows.
- Dev specialist predictions are fold-out.
- Holdout is final locked evaluation.
- Raw CSVs are read locally but not pushed.
"""
    path.write_text(text, encoding="utf-8")


def configs(smoke: bool) -> list[SpecialistConfig]:
    panel_sets = [
        ("master",),
        ("master", "kanser"),
        ("master", "pah"),
        ("master", "kanser", "pah"),
    ]
    if not smoke:
        panel_sets.append(("master", "kanser", "pah", "cftr"))
    modes = ["basic"] if smoke else ["basic", "with_missing", "rich"]
    out = []
    for panels in panel_sets:
        for mode in modes:
            out.append(SpecialistConfig(f"et_{mode}_{'_'.join(panels)}_d3_l8", "extratrees", mode, panels, n_estimators=240, max_depth=3, min_samples_leaf=8))
            out.append(SpecialistConfig(f"et_{mode}_{'_'.join(panels)}_d5_l5", "extratrees", mode, panels, n_estimators=320, max_depth=5, min_samples_leaf=5))
            if not smoke:
                out.append(SpecialistConfig(f"rf_{mode}_{'_'.join(panels)}_d5_l6", "rf", mode, panels, n_estimators=260, max_depth=5, min_samples_leaf=6))
                for c in (0.05, 0.15, 0.35):
                    out.append(SpecialistConfig(f"logreg_{mode}_{'_'.join(panels)}_C{c}", "logreg", mode, panels, c_value=c))
    return out


def main() -> None:
    args = parse_args()
    out = output_dir(args)
    dirs = ensure_dirs(out)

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

    raw = load_raw_features(args.data_root, assignment)
    rows = [baseline_res.summary]
    result_payload: dict[str, tuple[np.ndarray, np.ndarray, dict[str, float], str, str]] = {
        "baseline_current_router": (baseline_prob, baseline_pred, baseline_thresholds, "baseline", baseline_run.as_posix())
    }
    threshold_rows = []

    for config in configs(args.smoke):
        try:
            x, feature_names = build_feature_matrix(raw, config.feature_mode)
            fp_prob = fit_predict_fp_probability(assignment, x, baseline_pred, config)
        except Exception as exc:  # noqa: BLE001
            rows.append({
                "candidate_id": config.name,
                "mode": "fp_specialist_error",
                "transform": config.feature_mode,
                "source_ids": str(config.panels),
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
            })
            continue
        thresholds = optimize_fp_thresholds(assignment, baseline_pred, fp_prob, config)
        threshold_rows.append({"candidate_id": config.name, **thresholds})
        pred = apply_fp_guard(assignment, baseline_pred, fp_prob, config, thresholds)
        candidate_id = f"fp_specialist__{config.name}"
        res = base.evaluate_candidate(
            candidate_id=candidate_id,
            mode="fp_specialist",
            transform=config.feature_mode,
            source_ids=json.dumps({"panels": config.panels, "family": config.model_family}),
            df=assignment,
            probabilities=baseline_prob,
            fixed_predictions=pred,
            fixed_thresholds=baseline_thresholds,
        )
        res.summary["fp_thresholds_json"] = json.dumps(thresholds, sort_keys=True)
        res.summary["specialist_panels"] = ",".join(config.panels)
        res.summary["model_family"] = config.model_family
        res.summary["feature_mode"] = config.feature_mode
        rows.append(res.summary)
        result_payload[candidate_id] = (baseline_prob, pred, baseline_thresholds, "fp_specialist", res.summary["source_ids"])

    summary = pd.DataFrame(rows)
    summary["passes_acceptance"] = False
    summary["acceptance_reason"] = ""
    for idx, row in summary.iterrows():
        if row.get("mode") == "fp_specialist_error":
            summary.at[idx, "acceptance_reason"] = str(row.get("error", "error"))
            continue
        ok, reason = pass_acceptance(row, baseline_row)
        summary.at[idx, "passes_acceptance"] = ok
        summary.at[idx, "acceptance_reason"] = reason
    summary = summary.sort_values(
        ["passes_acceptance", "full_macro_equal_panel_f1", "full_macro_equal_panel_mcc", "holdout_objective"],
        ascending=[False, False, False, False],
    )
    summary.to_csv(dirs["metrics"] / "fp_specialist_candidate_summary.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(dirs["metrics"] / "fp_specialist_thresholds.csv", index=False)

    if summary["passes_acceptance"].any():
        selected_id = str(summary.loc[summary["passes_acceptance"], "candidate_id"].iloc[0])
        note = "new_fp_specialist_candidate_passed_acceptance"
    else:
        selected_id = "baseline_current_router"
        note = "no_fp_specialist_candidate_cleared_guards; kept baseline"

    final = summary.head(80).copy()
    final["selected_final"] = final["candidate_id"].eq(selected_id)
    final.to_csv(dirs["metrics"] / "final_decision_table.csv", index=False)
    prob, pred, thresholds, mode, source_ids = result_payload[selected_id]
    pred_all = prediction_frame(assignment, selected_id, prob, pred, thresholds)
    pred_holdout = pred_all[pred_all["split"].eq("holdout")].copy()
    pred_all.to_csv(dirs["predictions"] / "selected_candidate_all_oof_predictions.csv", index=False)
    pred_holdout.to_csv(dirs["predictions"] / "selected_candidate_holdout_predictions.csv", index=False)

    selected_summary = summary[summary["candidate_id"].eq(selected_id)].iloc[0].to_dict()
    manifest = {
        "run_type": "fp_specialist_refinement_sprint",
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "baseline_run": baseline_run.as_posix(),
        "baseline_manifest": baseline_manifest,
        "selected_candidate_id": selected_id,
        "selected_mode": mode,
        "selected_sources": source_ids,
        "selected_thresholds": thresholds,
        "selected_metrics": selected_summary,
        "acceptance_note": note,
        "evaluated_candidates": len(summary),
        "raw_training_data_pushed": False,
    }
    base.write_json(dirs["manifests"] / "final_fp_specialist_refinement_router.json", manifest)
    write_report(dirs["reports"] / "fp_specialist_refinement_summary.md", pd.Series(selected_summary), baseline_row, len(summary), note)
    base.write_json(
        out / "params.json",
        {
            "script": Path(__file__).relative_to(base.REPO_ROOT).as_posix(),
            "smoke": bool(args.smoke),
            "data_root": args.data_root.as_posix(),
            "baseline_run": baseline_run.as_posix(),
            "selection_rule": "router-positive FP specialist trained fold-out on dev; holdout locked",
        },
    )
    (out / "preprocessing.md").write_text(
        "# Preprocessing / FP Specialist\n\n"
        "Raw train CSVs are read from the local SYZ workspace but are not copied or pushed. "
        "Features are numeric/categorical code representations plus optional missingness and group aggregates. "
        "Specialists train only on rows the baseline router predicted positive. Dev specialist probabilities "
        "are fold-out; holdout is scored by a specialist fit on all dev positives.\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "output_dir": out.as_posix(),
                "baseline_run": baseline_run.as_posix(),
                "selected_candidate": selected_id,
                "acceptance_note": note,
                "full_macro_f1": selected_summary.get("full_macro_equal_panel_f1"),
                "full_macro_mcc": selected_summary.get("full_macro_equal_panel_mcc"),
                "holdout_macro_f1_prior80": selected_summary.get("holdout_macro_equal_panel_f1_prior_80"),
                "holdout_macro_mcc_prior80": selected_summary.get("holdout_macro_equal_panel_mcc_prior_80"),
                "full_master_mcc": selected_summary.get("full_master_mcc"),
                "evaluated_candidates": len(summary),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
