from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optimize_prior_shift_thresholds import (
    ROOT,
    comparison_to_source,
    evaluate_thresholds,
    select_panel_thresholds,
    summarize_selected,
)


DEFAULT_SOURCE_RUN = ROOT / "ensemble" / "alperen_03.06.2026-21.35"
MODEL_FAMILIES = ["catboost", "xgboost", "extratrees", "randomforest"]
LOCKED_PANELS = ["cftr", "kanser", "master"]
TARGET_PANEL = "pah"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search PAH-only benign-aware blends while locking CFTR/KANSER/MASTER predictions."
    )
    parser.add_argument("--source-run", default=str(DEFAULT_SOURCE_RUN))
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--primary-prior", type=float, default=0.80)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument("--max-f1-prior80-drop", type=float, default=0.005)
    parser.add_argument("--max-observed-f1-drop", type=float, default=0.005)
    parser.add_argument("--max-recall-drop", type=float, default=0.030)
    parser.add_argument("--min-recall", type=float, default=0.90)
    parser.add_argument(
        "--source-weight-grid",
        default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.60,0.70,0.80,0.90,1.00",
        help="Weights assigned to the non-current PAH source in current/source pair blends.",
    )
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def probability_hash(values: np.ndarray) -> str:
    rounded = np.round(values.astype(float), 12)
    return hashlib.sha1(rounded.tobytes()).hexdigest()


def numeric_probability_columns(df: pd.DataFrame) -> list[str]:
    excluded = {
        "fold",
        "y_true",
        "blend_y_pred",
        "selected_threshold",
        "prior_aware_threshold",
        "prior_aware_y_pred",
    }
    cols: list[str] = []
    for col in df.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            vals = pd.to_numeric(df[col], errors="coerce")
            if vals.notna().all() and vals.between(0.0, 1.0).all():
                cols.append(col)
    return cols


def load_source_predictions(source_run: Path) -> pd.DataFrame:
    path = source_run / "selected_blend_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing selected predictions: {path}")
    df = pd.read_csv(path)
    required = {"dataset", "fold", "Variant_ID", "y_true", "blend_y_prob", "prior_aware_threshold", "prior_aware_y_pred"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    return df


def collect_sources(base_predictions: pd.DataFrame) -> pd.DataFrame:
    pah = base_predictions[base_predictions["dataset"].eq(TARGET_PANEL)].copy()
    key_cols = ["dataset", "fold", "Variant_ID", "y_true"]
    out = pah[key_cols].copy()
    seen_hashes: dict[str, str] = {}

    def add_source(name: str, values: np.ndarray) -> None:
        nonlocal out
        clean_name = safe_slug(name).replace(".", "_")
        if not clean_name:
            return
        values = values.astype(float)
        if not np.isfinite(values).all():
            return
        if not ((values >= 0.0) & (values <= 1.0)).all():
            return
        h = probability_hash(values)
        if h in seen_hashes:
            return
        seen_hashes[h] = clean_name
        if clean_name in out.columns:
            clean_name = f"{clean_name}_{len(seen_hashes)}"
        out[clean_name] = values

    add_source("current_21_35", pah["blend_y_prob"].to_numpy(dtype=float))
    for col in numeric_probability_columns(pah):
        if col in {"blend_y_prob"}:
            continue
        add_source(f"source_run_{col}", pah[col].to_numpy(dtype=float))

    base_keys = pah[key_cols].copy()
    for family in MODEL_FAMILIES:
        family_dir = ROOT / family
        if not family_dir.exists():
            continue
        for pred_path in family_dir.rglob("cv_predictions.csv"):
            try:
                pred = pd.read_csv(pred_path)
            except Exception:
                continue
            if not {"dataset", "fold", "Variant_ID", "y_true", "y_prob"}.issubset(pred.columns):
                continue
            pred = pred[pred["dataset"].eq(TARGET_PANEL)][key_cols + ["y_prob"]].copy()
            if pred.empty:
                continue
            merged = base_keys.merge(pred, on=key_cols, how="left")
            if merged["y_prob"].isna().any():
                continue
            rel = pred_path.parent.relative_to(ROOT)
            add_source(f"{family}_{str(rel).replace('/', '_').replace(chr(92), '_')}", merged["y_prob"].to_numpy(dtype=float))

    return out


def source_pairs(sources: pd.DataFrame, source_weight_grid: list[float]) -> list[dict[str, Any]]:
    source_cols = [col for col in sources.columns if col not in ["dataset", "fold", "Variant_ID", "y_true"]]
    if "current_21_35" not in source_cols:
        raise ValueError("current_21_35 source is missing.")

    candidates: list[dict[str, Any]] = [{"label": "current_21_35", "weights": {"current_21_35": 1.0}}]
    for col in source_cols:
        if col != "current_21_35":
            candidates.append({"label": col, "weights": {col: 1.0}})

    for col in source_cols:
        if col == "current_21_35":
            continue
        for source_weight in source_weight_grid:
            current_weight = 1.0 - source_weight
            weights = {"current_21_35": current_weight, col: source_weight}
            label = f"current_21_35:{current_weight:.2f}+{col}:{source_weight:.2f}"
            candidates.append({"label": label, "weights": weights})

    return candidates


def apply_weights(sources: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    y_prob = np.zeros(len(sources), dtype=float)
    for source, weight in weights.items():
        y_prob += sources[source].to_numpy(dtype=float) * float(weight)
    return np.clip(y_prob, 0.0, 1.0)


def score_candidate(
    label: str,
    weights: dict[str, float],
    sources: pd.DataFrame,
    priors: list[float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    pred = sources[["dataset", "fold", "Variant_ID", "y_true"]].copy()
    pred["blend_y_prob"] = apply_weights(sources, weights)
    pred["selected_threshold"] = 0.5
    threshold_df = evaluate_thresholds(pred, priors)
    selected_rows = select_panel_thresholds(
        threshold_df=threshold_df,
        predictions=pred,
        primary_prior=args.primary_prior,
        max_expected_f1_drop=0.005,
        max_observed_f1_drop=args.max_observed_f1_drop,
        max_recall_drop=args.max_recall_drop,
        min_recall=args.min_recall,
    )
    row = selected_rows[selected_rows["strategy"].eq("f1_preserving_prior_mcc_guarded")].iloc[0].to_dict()
    row["candidate"] = label
    row["weights_json"] = json.dumps(weights, sort_keys=True)
    return row


def select_best_candidate(candidate_df: pd.DataFrame, baseline: pd.Series, args: argparse.Namespace) -> pd.Series:
    no_f1_loss = candidate_df[
        (candidate_df["f1_prior_80"] >= float(baseline["f1_prior_80"]))
        & (candidate_df["f1"] >= float(baseline["f1"]) - args.max_observed_f1_drop)
        & (candidate_df["recall"] >= args.min_recall)
        & (candidate_df["mcc_prior_80"] > float(baseline["mcc_prior_80"]))
        & (candidate_df["specificity"] >= float(baseline["specificity"]))
    ].copy()
    if not no_f1_loss.empty:
        return no_f1_loss.sort_values(
            ["f1_prior_80", "mcc_prior_80", "specificity", "mcc", "precision_prior_80", "recall"],
            ascending=[False, False, False, False, False, False],
        ).iloc[0]

    accepted = candidate_df[
        (candidate_df["f1_prior_80"] >= float(baseline["f1_prior_80"]) - args.max_f1_prior80_drop)
        & (candidate_df["f1"] >= float(baseline["f1"]) - args.max_observed_f1_drop)
        & (candidate_df["recall"] >= args.min_recall)
        & (candidate_df["mcc_prior_80"] > float(baseline["mcc_prior_80"]))
        & (candidate_df["specificity"] >= float(baseline["specificity"]))
    ].copy()
    if accepted.empty:
        accepted = candidate_df[
            (candidate_df["f1_prior_80"] >= float(baseline["f1_prior_80"]) - args.max_f1_prior80_drop)
            & (candidate_df["f1"] >= float(baseline["f1"]) - args.max_observed_f1_drop)
            & (candidate_df["recall"] >= args.min_recall)
        ].copy()
    if accepted.empty:
        accepted = candidate_df.copy()
    return accepted.sort_values(
        ["f1_prior_80", "mcc_prior_80", "specificity", "mcc", "precision_prior_80", "recall"],
        ascending=[False, False, False, False, False, False],
    ).iloc[0]


def build_final_predictions(base_predictions: pd.DataFrame, sources: pd.DataFrame, selected: pd.Series) -> pd.DataFrame:
    out = base_predictions.copy()
    weights = json.loads(selected["weights_json"])
    new_pah_prob = apply_weights(sources, weights)
    pah_index = out[out["dataset"].eq(TARGET_PANEL)].index
    out.loc[pah_index, "blend_y_prob"] = new_pah_prob
    out.loc[pah_index, "prior_aware_threshold"] = float(selected["threshold"])
    out.loc[pah_index, "prior_aware_y_pred"] = (new_pah_prob >= float(selected["threshold"])).astype(int)
    out.loc[pah_index, "threshold_policy"] = "pah_benign_aware_blend"
    out.loc[pah_index, "weights_json"] = selected["weights_json"]
    return out


def write_note(
    output_dir: Path,
    source_run: Path,
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    selected: pd.Series,
    baseline: pd.Series,
) -> None:
    def fmt(value: Any, digits: int = 6) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.{digits}f}"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        return str(value)

    macro = summary[summary["scope"].eq("macro_equal_panel")].iloc[0]
    pooled = summary[summary["scope"].eq("pooled_all_rows")].iloc[0]
    pah = summary[summary["scope"].eq(TARGET_PANEL)].iloc[0]
    macro_delta = comparison[comparison["scope"].eq("macro_equal_panel")].iloc[0]
    pah_delta = comparison[comparison["scope"].eq(TARGET_PANEL)].iloc[0]

    lines = [
        f"# PAH benign-aware blend search - {output_dir.name}",
        "",
        "## Amaç",
        "",
        "Bu koşu CFTR, KANSER ve MASTER tahminlerini kilitli tutar. Yalnız PAH için mevcut olasılığa alternatif model kaynakları kontrollü biçimde karıştırılır. Seçim F1@80 kaybını sınırlarken MCC ve specificity artışı arar.",
        "",
        "## Kaynak",
        "",
        f"- Source run: `{source_run.relative_to(ROOT)}`",
        "- Locked panels: `cftr`, `kanser`, `master`",
        "- Target panel: `pah`",
        "",
        "## Seçilen PAH Adayı",
        "",
        f"- Candidate: `{selected['candidate']}`",
        f"- Weights: `{selected['weights_json']}`",
        f"- Threshold: `{fmt(selected['threshold'])}`",
        "",
        "| PAH metric | Baseline | Selected | Delta |",
        "|---|---:|---:|---:|",
    ]
    for col in ["f1", "mcc", "precision", "recall", "specificity", "f1_prior_80", "mcc_prior_80", "fp", "fn"]:
        lines.append(f"| {col} | {fmt(baseline[col])} | {fmt(pah[col])} | {fmt(pah_delta[col + '_delta'])} |")

    lines.extend(
        [
            "",
            "## Genel Özet",
            "",
            "| Scope | F1 | MCC | Specificity | F1@80 | MCC@80 | FP | FN |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| Macro | {fmt(macro['f1'])} | {fmt(macro['mcc'])} | {fmt(macro['specificity'])} | {fmt(macro['f1_prior_80'])} | {fmt(macro['mcc_prior_80'])} | {fmt(macro['fp'], 0)} | {fmt(macro['fn'], 0)} |",
            f"| Pooled | {fmt(pooled['f1'])} | {fmt(pooled['mcc'])} | {fmt(pooled['specificity'])} | {fmt(pooled['f1_prior_80'])} | {fmt(pooled['mcc_prior_80'])} | {fmt(pooled['fp'], 0)} | {fmt(pooled['fn'], 0)} |",
            "",
            "## Kaynak Run'a Göre Macro Değişim",
            "",
            "| F1 delta | MCC delta | Specificity delta | F1@80 delta | MCC@80 delta | FP delta | FN delta |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            f"| {fmt(macro_delta['f1_delta'])} | {fmt(macro_delta['mcc_delta'])} | {fmt(macro_delta['specificity_delta'])} | {fmt(macro_delta['f1_prior_80_delta'])} | {fmt(macro_delta['mcc_prior_80_delta'])} | {fmt(macro_delta['fp_delta'], 0)} | {fmt(macro_delta['fn_delta'], 0)} |",
            "",
        ]
    )
    (output_dir / "experiment_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_run = Path(args.source_run).resolve()
    priors = [float(item.strip()) for item in args.priors.split(",") if item.strip()]
    if args.primary_prior not in priors:
        priors.append(args.primary_prior)
        priors = sorted(set(priors))
    source_weight_grid = [float(item.strip()) for item in args.source_weight_grid.split(",") if item.strip()]

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    output_dir = ROOT / "ensemble" / f"{safe_slug(args.github_login)}_{timestamp}"
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    base_predictions = load_source_predictions(source_run)
    sources = collect_sources(base_predictions)
    candidates = source_pairs(sources, source_weight_grid)

    rows = [score_candidate(item["label"], item["weights"], sources, priors, args) for item in candidates]
    candidate_df = pd.DataFrame(rows)
    baseline = candidate_df[candidate_df["candidate"].eq("current_21_35")].iloc[0]
    selected = select_best_candidate(candidate_df, baseline, args)

    final_predictions = build_final_predictions(base_predictions, sources, selected)
    selected_summary = summarize_selected(final_predictions, priors)
    source_summary = summarize_selected(base_predictions, priors)
    comparison = comparison_to_source(source_summary, selected_summary)

    candidate_df.sort_values(
        ["mcc_prior_80", "mcc", "specificity", "f1_prior_80"],
        ascending=[False, False, False, False],
    ).to_csv(output_dir / "pah_candidate_scores.csv", index=False)
    pd.DataFrame([selected.to_dict()]).to_csv(output_dir / "selected_pah_blend.csv", index=False)
    sources.to_csv(output_dir / "pah_source_predictions.csv", index=False)
    final_predictions.to_csv(output_dir / "selected_blend_predictions.csv", index=False)
    selected_summary.to_csv(output_dir / "selected_summary.csv", index=False)
    selected_summary.to_csv(output_dir / "results_summary.csv", index=False)
    source_summary.to_csv(output_dir / "source_selected_summary.csv", index=False)
    comparison.to_csv(output_dir / "comparison_to_source.csv", index=False)

    params = {
        "run_type": "pah_benign_aware_blend_search",
        "source_run": str(source_run.relative_to(ROOT)),
        "locked_panels": LOCKED_PANELS,
        "target_panel": TARGET_PANEL,
        "primary_prior": args.primary_prior,
        "scenario_priors": priors,
        "acceptance": {
            "max_f1_prior80_drop": args.max_f1_prior80_drop,
            "max_observed_f1_drop": args.max_observed_f1_drop,
            "max_recall_drop": args.max_recall_drop,
            "min_recall": args.min_recall,
        },
        "selected_candidate": selected["candidate"],
        "selected_weights": json.loads(selected["weights_json"]),
        "selected_threshold": float(selected["threshold"]),
        "source_count": int(len([col for col in sources.columns if col not in ["dataset", "fold", "Variant_ID", "y_true"]])),
        "candidate_count": int(len(candidate_df)),
    }
    (output_dir / "model_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    write_note(output_dir, source_run, selected_summary, comparison, selected, baseline)

    print(f"Wrote PAH benign-aware blend run: {output_dir}")
    print(selected_summary[selected_summary["scope"].isin(["macro_equal_panel", "pooled_all_rows", TARGET_PANEL])].to_string(index=False))
    print("\nSelected PAH candidate:")
    print(pd.DataFrame([selected.to_dict()]).to_string(index=False))


if __name__ == "__main__":
    main()
