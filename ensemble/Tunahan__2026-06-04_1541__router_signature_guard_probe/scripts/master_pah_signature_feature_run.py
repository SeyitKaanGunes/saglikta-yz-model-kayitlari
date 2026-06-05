#!/usr/bin/env python3
"""Signature-feature experiment for MASTER/PAH MCC pressure points.

This run takes the error-signature audit and turns it into leak-safe model
features: fixed missing/zero/log/extreme flags, family ratios, and CAT/AA
pattern keys. It is intentionally focused on the current bottleneck panels.
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning

from hidden_test_strategy_experiments import build_hidden_training_pools, read_hard_negative_ids, weighted_pool
from score_lift_experiments import PANEL_NAMES
from score_maximization_experiments import ID_COL, MODEL_ID_COL, TARGET_COL, load_importance_order
from teknofest_report_pipeline import (
    discover_input_files,
    feature_columns,
    infer_categorical_columns,
    infer_missing_indicator_columns,
    read_inputs,
)
from unified_score_boost_experiments import (
    PANELS,
    UnifiedCandidate,
    build_feature_frames,
    evaluate_candidate_seed,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "master_pah_signature_feature_run"
CURRENT_ROUTER_MACRO_F1 = 0.8275301635499004
CURRENT_ROUTER_MACRO_MCC = 0.7300376261074363
CURRENT_MASTER_MCC = 0.5870908553082017
CURRENT_PAH_MCC = 0.6473856718448013
CURRENT_MASTER_F1 = 0.6483516483516484
CURRENT_PAH_F1 = 0.8611111111111112

warnings.filterwarnings("ignore", category=PerformanceWarning)

SIGNATURE_NUMERIC_COLS = [
    "AL_234",
    "AL_286",
    "AL_241",
    "AL_193",
    "AL_77",
    "AL_210",
    "AL_317",
    "AL_260",
    "AL_207",
    "AL_247",
    "AL_304",
    "AL_294",
    "AL_96",
    "AL_253",
    "AL_94",
    "AL_132",
    "AL_90",
    "AL_301",
    "AL_86",
    "AL_214",
    "EK_2",
    "EK_3",
    "EK_7",
]
SIGNATURE_CAT_COLS = ["CAT_1", "CAT_2", "CAT_3", "CAT_4", "CAT_5", "AA_1", "AA_2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MASTER/PAH signature-feature search.")
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", default="7,42,202,404")
    parser.add_argument("--configs", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "metrics": output_dir / "metrics",
        "predictions": output_dir / "predictions",
        "reports": output_dir / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def parse_seeds(raw: str, smoke: bool) -> list[int]:
    seeds = [int(part.strip()) for part in raw.split(",") if part.strip()]
    return seeds[:2] if smoke else seeds


def cat_missing_key(series: pd.Series) -> pd.Series:
    text = series.astype("string").fillna("NA").replace({"": "NA", "<NA>": "NA", "nan": "NA"})
    return text.astype(str)


def numeric_state(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    state = pd.Series("MID", index=values.index, dtype="object")
    state[numeric.isna()] = "MISSING"
    state[numeric.fillna(0.0).eq(0.0)] = "ZERO"
    state[numeric.abs().le(1e-6) & numeric.notna() & ~numeric.eq(0.0)] = "TINY"
    state[numeric.ge(0.9)] = "HIGH"
    return state.astype(str)


def add_signature_features(
    raw_frames: dict[str, pd.DataFrame],
    frames: dict[str, pd.DataFrame],
    features: list[str],
    categorical_cols: list[str],
    schema: dict[str, Any],
) -> tuple[dict[str, pd.DataFrame], list[str], list[str], dict[str, Any]]:
    signature_features: list[str] = []
    signature_cats: list[str] = []
    present_numeric = [col for col in SIGNATURE_NUMERIC_COLS if col in next(iter(raw_frames.values())).columns]
    for panel, frame in frames.items():
        raw = raw_frames[panel]
        out = frame.copy()
        sig_matrix = pd.DataFrame(index=raw.index)
        for col in present_numeric:
            numeric = pd.to_numeric(raw[col], errors="coerce")
            base = f"SIG_{col}"
            out[f"{base}_missing"] = numeric.isna().astype(float)
            out[f"{base}_zero"] = numeric.fillna(0.0).eq(0.0).astype(float)
            out[f"{base}_tiny"] = (numeric.abs().le(1e-6) & numeric.notna()).astype(float)
            out[f"{base}_high"] = numeric.ge(0.9).fillna(False).astype(float)
            out[f"{base}_log_abs"] = np.log1p(numeric.abs()).replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
            out[f"{base}_state"] = numeric_state(raw[col])
            sig_matrix[col] = numeric
            if panel == "MASTER":
                signature_features.extend(
                    [
                        f"{base}_missing",
                        f"{base}_zero",
                        f"{base}_tiny",
                        f"{base}_high",
                        f"{base}_log_abs",
                        f"{base}_state",
                    ]
                )
                signature_cats.append(f"{base}_state")

        out["SIG_selected_missing_count"] = sig_matrix.isna().sum(axis=1).astype(float)
        out["SIG_selected_zero_count"] = sig_matrix.fillna(0.0).eq(0.0).sum(axis=1).astype(float)
        out["SIG_selected_tiny_count"] = sig_matrix.abs().le(1e-6).sum(axis=1).astype(float)
        out["SIG_selected_high_count"] = sig_matrix.ge(0.9).sum(axis=1).astype(float)
        out["SIG_selected_log_abs_mean"] = np.log1p(sig_matrix.abs()).replace([np.inf, -np.inf], np.nan).mean(axis=1).fillna(0.0).astype(float)
        out["SIG_selected_log_abs_max"] = np.log1p(sig_matrix.abs()).replace([np.inf, -np.inf], np.nan).max(axis=1).fillna(0.0).astype(float)

        al_cols = [col for col in raw.columns if col.startswith("AL_")]
        ek_cols = [col for col in raw.columns if col.startswith("EK_")]
        al = raw[al_cols].apply(pd.to_numeric, errors="coerce")
        ek = raw[ek_cols].apply(pd.to_numeric, errors="coerce")
        al_mean = al.mean(axis=1).fillna(0.0)
        ek_mean = ek.mean(axis=1).fillna(0.0)
        out["SIG_EK_AL_mean_ratio"] = (ek_mean / (al_mean.abs() + 1e-6)).replace([np.inf, -np.inf], 0.0).astype(float)
        out["SIG_EK_AL_missing_gap"] = (ek.isna().mean(axis=1).fillna(0.0) - al.isna().mean(axis=1).fillna(0.0)).astype(float)
        out["SIG_EK_AL_high_gap"] = (ek.ge(0.9).mean(axis=1).fillna(0.0) - al.ge(0.9).mean(axis=1).fillna(0.0)).astype(float)

        cat_values = {col: cat_missing_key(raw[col]) if col in raw.columns else pd.Series("NA", index=raw.index) for col in SIGNATURE_CAT_COLS}
        out["SIG_CAT12_key"] = cat_values["CAT_1"] + "|" + cat_values["CAT_2"]
        out["SIG_CAT345_key"] = cat_values["CAT_3"] + "|" + cat_values["CAT_4"] + "|" + cat_values["CAT_5"]
        out["SIG_AA_key"] = cat_values["AA_1"] + ">" + cat_values["AA_2"]
        out["SIG_CAT_AA_key"] = out["SIG_CAT12_key"].astype(str) + "||" + out["SIG_AA_key"].astype(str)
        cat_missing = pd.DataFrame({col: cat_values[col].isin(["NA", "./."]) for col in SIGNATURE_CAT_COLS}, index=raw.index)
        out["SIG_CAT_AA_missing_pattern"] = cat_missing.astype(int).astype(str).agg("".join, axis=1)

        if panel == "MASTER":
            signature_features.extend(
                [
                    "SIG_selected_missing_count",
                    "SIG_selected_zero_count",
                    "SIG_selected_tiny_count",
                    "SIG_selected_high_count",
                    "SIG_selected_log_abs_mean",
                    "SIG_selected_log_abs_max",
                    "SIG_EK_AL_mean_ratio",
                    "SIG_EK_AL_missing_gap",
                    "SIG_EK_AL_high_gap",
                    "SIG_CAT12_key",
                    "SIG_CAT345_key",
                    "SIG_AA_key",
                    "SIG_CAT_AA_key",
                    "SIG_CAT_AA_missing_pattern",
                ]
            )
            signature_cats.extend(["SIG_CAT12_key", "SIG_CAT345_key", "SIG_AA_key", "SIG_CAT_AA_key", "SIG_CAT_AA_missing_pattern"])
        frames[panel] = out

    feature_order = list(dict.fromkeys(features + signature_features))
    cat_order = [col for col in list(dict.fromkeys(categorical_cols + signature_cats)) if col in feature_order]
    schema = dict(schema)
    schema["signature_feature_columns"] = [col for col in feature_order if col.startswith("SIG_")]
    schema["signature_source_numeric_columns"] = present_numeric
    schema["signature_source_categorical_columns"] = SIGNATURE_CAT_COLS
    schema["feature_recipe"] = f"{schema.get('feature_recipe', 'unknown')}+master_pah_signature_features"
    return frames, feature_order, cat_order, schema


def build_signature_pools(frames: dict[str, pd.DataFrame], hard_negative_ids: set[str]) -> dict[str, pd.DataFrame]:
    pools = build_hidden_training_pools(frames, hard_negative_ids)
    all_labeled = pools["all_labeled_dedup"]
    panel_weighted = pools["panel_weighted_all_labeled"]
    pools["sig_neg20_all"] = weighted_pool(all_labeled, label_weights={0: 2.0, 1: 1.0}, hard_negative_ids=hard_negative_ids, hard_negative_weight=2.5)
    pools["sig_neg30_all"] = weighted_pool(all_labeled, label_weights={0: 3.0, 1: 1.0}, hard_negative_ids=hard_negative_ids, hard_negative_weight=2.0)
    pools["sig_neg20_panel"] = weighted_pool(panel_weighted, label_weights={0: 2.0, 1: 1.0}, panel_weights={"PAH": 1.35, "KANSER": 1.15, "CFTR": 1.10})
    pools["sig_master_pah_guard"] = weighted_pool(
        panel_weighted,
        panel_weights={"MASTER": 1.10, "PAH": 1.55, "KANSER": 1.05, "CFTR": 1.05},
        label_weights={0: 2.25, 1: 1.0},
        hard_negative_ids=hard_negative_ids,
        hard_negative_weight=2.5,
    )
    return pools


def candidates(limit: int, smoke: bool) -> list[UnifiedCandidate]:
    grid = [
        UnifiedCandidate(
            "sig_panelte_neg20_d4_l232",
            "CatBoost",
            {"iterations": 550, "depth": 4, "learning_rate": 0.024, "l2_leaf_reg": 32.0, "random_strength": 2.0, "bagging_temperature": 0.5},
            "panel_feature_plus_te",
            "sig_neg20_panel",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "sig_panelte_neg30_d4_l240",
            "CatBoost",
            {"iterations": 650, "depth": 4, "learning_rate": 0.02, "l2_leaf_reg": 40.0, "random_strength": 3.0, "bagging_temperature": 0.5},
            "panel_feature_plus_te",
            "sig_neg30_all",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "sig_panelte_master_pah_guard_d5",
            "CatBoost",
            {"iterations": 700, "depth": 5, "learning_rate": 0.018, "l2_leaf_reg": 36.0, "random_strength": 2.0, "bagging_temperature": 1.0},
            "panel_feature_plus_te",
            "sig_master_pah_guard",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "sig_panelte_sqrtbalanced_d4",
            "CatBoost",
            {"iterations": 650, "depth": 4, "learning_rate": 0.025, "l2_leaf_reg": 28.0, "random_strength": 1.5, "bagging_temperature": 0.0, "auto_class_weights": "SqrtBalanced"},
            "panel_feature_plus_te",
            "sig_neg20_all",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "sig_scoremax_neg20_d5",
            "CatBoost",
            {"iterations": 700, "depth": 5, "learning_rate": 0.018, "l2_leaf_reg": 34.0, "random_strength": 1.5, "bagging_temperature": 1.0},
            "score_max_stats",
            "sig_neg20_all",
            True,
            "top300",
        ),
        UnifiedCandidate(
            "sig_panelte_extratrees_diversity",
            "ExtraTrees",
            {"n_estimators": 700, "min_samples_leaf": 2},
            "panel_feature_plus_te",
            "sig_master_pah_guard",
            False,
            "top300",
        ),
    ]
    if smoke:
        return grid[:3]
    return grid[:limit]


def score_choice(row: pd.Series) -> float:
    return 0.45 * float(row["mcc"]) + 0.35 * float(row["f1"]) + 0.12 * float(row["precision"]) + 0.08 * float(row["recall"])


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    chosen_rows = []
    for (candidate, model_id, seed), group in results.groupby(["candidate", MODEL_ID_COL, "seed"], dropna=False):
        selected = {}
        for panel in PANELS:
            split = "official_like_master" if panel == "MASTER" else "panel_no_overlap"
            sub = group[(group["dataset"] == panel) & (group["split_name"] == split) & (group["threshold_mode"].isin(["f1_tuned", "mcc_tuned"]))]
            if sub.empty:
                continue
            ranked = sub.assign(__choice=sub.apply(score_choice, axis=1)).sort_values(["__choice", "mcc", "f1"], ascending=False)
            selected[panel] = ranked.iloc[0].drop(labels=["__choice"]).to_dict()
        if len(selected) < 4:
            continue
        macro_f1 = float(np.mean([selected[p]["f1"] for p in PANELS]))
        macro_mcc = float(np.mean([selected[p]["mcc"] for p in PANELS]))
        macro_precision = float(np.mean([selected[p]["precision"] for p in PANELS]))
        master = selected["MASTER"]
        pah = selected["PAH"]
        kanser = selected["KANSER"]
        cftr = selected["CFTR"]
        objective = (
            0.32 * macro_f1
            + 0.32 * macro_mcc
            + 0.14 * (0.55 * master["f1"] + 0.45 * master["mcc"])
            + 0.12 * (0.55 * pah["f1"] + 0.45 * pah["mcc"])
            + 0.10 * macro_precision
        )
        guard = (
            master["precision"] >= 0.55
            and pah["recall"] >= 0.90
            and kanser["f1"] >= 0.80
            and cftr["f1"] >= 0.85
        )
        chosen_rows.append(
            {
                "candidate": candidate,
                MODEL_ID_COL: model_id,
                "seed": seed,
                "macro_f1": macro_f1,
                "macro_mcc": macro_mcc,
                "macro_precision": macro_precision,
                "master_f1": master["f1"],
                "master_mcc": master["mcc"],
                "master_precision": master["precision"],
                "master_recall": master["recall"],
                "master_threshold": master["threshold"],
                "pah_f1": pah["f1"],
                "pah_mcc": pah["mcc"],
                "pah_precision": pah["precision"],
                "pah_recall": pah["recall"],
                "pah_threshold": pah["threshold"],
                "kanser_f1": kanser["f1"],
                "cftr_f1": cftr["f1"],
                "objective": objective,
                "guardrail_pass": bool(guard),
                "beats_router_macro_mcc": macro_mcc > CURRENT_ROUTER_MACRO_MCC,
                "beats_router_master_mcc": master["mcc"] > CURRENT_MASTER_MCC,
                "beats_router_pah_mcc": pah["mcc"] > CURRENT_PAH_MCC,
                "beats_router_macro_f1": macro_f1 > CURRENT_ROUTER_MACRO_F1,
            }
        )
    if not chosen_rows:
        return pd.DataFrame()
    return pd.DataFrame(chosen_rows).sort_values(["guardrail_pass", "objective", "macro_mcc"], ascending=False)


def write_report(path: Path, summary: pd.DataFrame) -> None:
    lines = [
        "# MASTER + PAH Signature Feature Run",
        "",
        "Bu kosu rapor yazimi degil; hata imzasindan turetilen yeni feature/weight denemesidir.",
        "",
        f"Baseline router macro F1/MCC: `{CURRENT_ROUTER_MACRO_F1:.4f} / {CURRENT_ROUTER_MACRO_MCC:.4f}`",
        f"Baseline MASTER MCC: `{CURRENT_MASTER_MCC:.4f}`, PAH MCC: `{CURRENT_PAH_MCC:.4f}`",
        "",
        "## Candidate Summary",
        "",
    ]
    if summary.empty:
        lines.append("No complete candidate summary was produced.")
    else:
        cols = [
            "candidate",
            "seed",
            "macro_f1",
            "macro_mcc",
            "master_f1",
            "master_mcc",
            "master_precision",
            "pah_f1",
            "pah_mcc",
            "pah_recall",
            "kanser_f1",
            "cftr_f1",
            "guardrail_pass",
        ]
        lines.append(markdown_table(summary[cols].head(12)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    display = df.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda value: f"{float(value):.4f}")
    headers = list(display.columns)
    rows = display.astype(str).values.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(args.output_dir)
    seeds = parse_seeds(args.seeds, args.smoke)

    files = discover_input_files(args.data_root)
    raw_frames = read_inputs(files)
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)
    hard_negative_ids = read_hard_negative_ids(args.data_root)
    importance_order = load_importance_order(args.data_root / "outputs" / "metrics" / "master_feature_importance.csv")

    all_results: list[dict[str, Any]] = []
    all_predictions: list[dict[str, Any]] = []
    for recipe in ["panel_feature_plus_te", "score_max_stats"]:
        frames, features, cats, schema = build_feature_frames(raw_frames, base_features, categorical_cols, indicator_cols, recipe)
        frames, features, cats, schema = add_signature_features(raw_frames, frames, features, cats, schema)
        pools = build_signature_pools(frames, hard_negative_ids)
        recipe_candidates = [candidate for candidate in candidates(args.configs, args.smoke) if candidate.feature_recipe == recipe]
        for candidate in recipe_candidates:
            for seed in seeds:
                rows, preds = evaluate_candidate_seed(candidate, seed, "signature", frames, pools, features, cats, importance_order)
                for row in rows:
                    row["signature_features"] = len(schema["signature_feature_columns"])
                all_results.extend(rows)
                all_predictions.extend(preds)

    results = pd.DataFrame(all_results)
    predictions = pd.DataFrame(all_predictions)
    summary = summarize(results) if not results.empty else pd.DataFrame()
    results.to_csv(dirs["metrics"] / "raw_metrics.csv", index=False)
    predictions.to_csv(dirs["predictions"] / "signature_prediction_pool.csv", index=False)
    summary.to_csv(dirs["metrics"] / "signature_candidate_summary.csv", index=False)
    write_report(dirs["reports"] / "master_pah_signature_feature_summary.md", summary)


if __name__ == "__main__":
    main()
