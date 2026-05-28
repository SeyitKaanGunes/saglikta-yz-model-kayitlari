from __future__ import annotations

import argparse
import ast
import json
import re
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from train_catboost_preprocess_experiment import ROOT


CATBOOST_SINGLE_RUNS = {
    "cftr": "seyitkaangunes_27.05.2026-23.53",
    "kanser": "seyitkaangunes_27.05.2026-23.40",
    "master": "seyitkaangunes_27.05.2026-23.48",
    "pah": "seyitkaangunes_27.05.2026-23.14",
}

SOURCE_RUNS = {
    "catboost_seed_ensemble": ("catboost", "seyitkaangunes_28.05.2026-00.10"),
    "xgboost": ("xgboost", "seyitkaangunes_28.05.2026-00.35"),
    "extratrees": ("extratrees", "seyitkaangunes_28.05.2026-00.40"),
    "randomforest": ("randomforest", "seyitkaangunes_28.05.2026-00.45"),
}

SOURCES = ["catboost_single_panel", *SOURCE_RUNS]
OBJECTIVES = ["mcc_05", "best_mcc", "balanced_accuracy_05", "f1_05"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize panel blends for official-like metrics.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--selection-objective", default="mcc_05", choices=OBJECTIVES)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def load_source(source: str) -> pd.DataFrame:
    if source == "catboost_single_panel":
        parts = []
        for dataset, run_id in CATBOOST_SINGLE_RUNS.items():
            df = pd.read_csv(ROOT / "catboost" / run_id / "cv_predictions.csv")
            parts.append(
                df[df["dataset"].eq(dataset)][["dataset", "fold", "Variant_ID", "y_true", "y_prob"]]
                .rename(columns={"y_prob": source})
            )
        return pd.concat(parts, ignore_index=True)

    family, run_id = SOURCE_RUNS[source]
    df = pd.read_csv(ROOT / family / run_id / "cv_predictions.csv")
    return df[["dataset", "fold", "Variant_ID", "y_true", "y_prob"]].rename(columns={"y_prob": source})


def aligned_predictions() -> pd.DataFrame:
    merged = load_source(SOURCES[0])
    for source in SOURCES[1:]:
        merged = merged.merge(
            load_source(source),
            on=["dataset", "fold", "Variant_ID", "y_true"],
            how="inner",
        )
    return merged


def candidate_weights() -> list[tuple[str, dict[str, float]]]:
    candidates: list[tuple[str, dict[str, float]]] = []
    for source in SOURCES:
        candidates.append((source, {source: 1.0}))

    for left, right in combinations(SOURCES, 2):
        for left_weight in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            weights = {left: left_weight, right: 1.0 - left_weight}
            candidates.append(("+".join(f"{k}:{v:.2f}" for k, v in weights.items()), weights))

    non_primary = [source for source in SOURCES if source != "catboost_single_panel"]
    for second, third in combinations(non_primary, 2):
        for primary_weight in [0.5, 0.6, 0.7, 0.8]:
            remainder = 1.0 - primary_weight
            for second_weight in [remainder / 2.0, remainder * 0.25, remainder * 0.75]:
                weights = {
                    "catboost_single_panel": primary_weight,
                    second: second_weight,
                    third: remainder - second_weight,
                }
                candidates.append(("+".join(f"{k}:{v:.2f}" for k, v in weights.items()), weights))

    return candidates


def candidate_thresholds(y_prob: np.ndarray) -> np.ndarray:
    return np.unique(np.concatenate([np.array([0.5]), np.quantile(y_prob, np.linspace(0.02, 0.98, 97))]))


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    thresholds = candidate_thresholds(y_prob)
    best_threshold = 0.5
    best_score = float(f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0))
    for threshold in thresholds:
        score = f1_score(y_true, (y_prob >= threshold).astype(int), zero_division=0)
        if score > best_score:
            best_threshold = float(threshold)
            best_score = float(score)
    return best_threshold, best_score


def best_mcc_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    thresholds = candidate_thresholds(y_prob)
    best_threshold = 0.5
    best_score = float(matthews_corrcoef(y_true, (y_prob >= 0.5).astype(int)))
    for threshold in thresholds:
        score = matthews_corrcoef(y_true, (y_prob >= threshold).astype(int))
        if score > best_score:
            best_threshold = float(threshold)
            best_score = float(score)
    return best_threshold, best_score


def specificity_from_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) else 0.0


def score_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    f1_threshold, best_f1 = best_f1_threshold(y_true, y_prob)
    mcc_threshold, best_mcc = best_mcc_threshold(y_true, y_prob)
    pred_05 = (y_prob >= 0.5).astype(int)
    pred_f1 = (y_prob >= f1_threshold).astype(int)
    pred_mcc = (y_prob >= mcc_threshold).astype(int)
    return {
        "accuracy_05": float(accuracy_score(y_true, pred_05)),
        "balanced_accuracy_05": float(balanced_accuracy_score(y_true, pred_05)),
        "mcc_05": float(matthews_corrcoef(y_true, pred_05)),
        "f1_05": float(f1_score(y_true, pred_05, zero_division=0)),
        "precision_05": float(precision_score(y_true, pred_05, zero_division=0)),
        "recall_05": float(recall_score(y_true, pred_05, zero_division=0)),
        "specificity_05": specificity_from_confusion(y_true, pred_05),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "best_f1_threshold": f1_threshold,
        "best_f1": best_f1,
        "mcc_at_best_f1_threshold": float(matthews_corrcoef(y_true, pred_f1)),
        "best_mcc_threshold": mcc_threshold,
        "best_mcc": best_mcc,
        "f1_at_best_mcc_threshold": float(f1_score(y_true, pred_mcc, zero_division=0)),
        "balanced_accuracy_at_best_mcc_threshold": float(balanced_accuracy_score(y_true, pred_mcc)),
        "precision_at_best_mcc_threshold": float(precision_score(y_true, pred_mcc, zero_division=0)),
        "recall_at_best_mcc_threshold": float(recall_score(y_true, pred_mcc, zero_division=0)),
        "specificity_at_best_mcc_threshold": specificity_from_confusion(y_true, pred_mcc),
    }


def evaluate_candidates(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    candidates = candidate_weights()
    for dataset, group in predictions.groupby("dataset"):
        y_true = group["y_true"].to_numpy()
        source_probs = {source: group[source].to_numpy() for source in SOURCES}
        for label, weights in candidates:
            y_prob = np.zeros(len(group), dtype=float)
            for source, weight in weights.items():
                y_prob += source_probs[source] * weight
            row = {
                "dataset": dataset,
                "blend": label,
                "weights_json": json.dumps(weights, sort_keys=True),
            }
            row.update(score_predictions(y_true, y_prob))
            rows.append(row)
    return pd.DataFrame(rows)


def apply_weights(group: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    y_prob = np.zeros(len(group), dtype=float)
    for source, weight in weights.items():
        y_prob += group[source].to_numpy() * float(weight)
    return y_prob


def selected_predictions(predictions: pd.DataFrame, selected: pd.DataFrame, objective: str) -> pd.DataFrame:
    parts = []
    for _, row in selected.iterrows():
        dataset = row["dataset"]
        weights = ast.literal_eval(row["weights_json"])
        group = predictions[predictions["dataset"].eq(dataset)].copy()
        group["blend_y_prob"] = apply_weights(group, weights)
        group["blend"] = row["blend"]
        group["selection_objective"] = objective
        group["mcc_threshold"] = row["best_mcc_threshold"]
        group["f1_threshold"] = row["best_f1_threshold"]
        group["blend_y_pred_05"] = (group["blend_y_prob"] >= 0.5).astype(int)
        group["blend_y_pred_mcc_threshold"] = (group["blend_y_prob"] >= row["best_mcc_threshold"]).astype(int)
        group["blend_y_pred_f1_threshold"] = (group["blend_y_prob"] >= row["best_f1_threshold"]).astype(int)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def macro_summary(candidate_df: pd.DataFrame) -> pd.DataFrame:
    return (
        candidate_df.groupby("blend", as_index=False)
        .agg(
            macro_mcc_05=("mcc_05", "mean"),
            macro_best_mcc=("best_mcc", "mean"),
            macro_f1_05=("f1_05", "mean"),
            macro_best_f1=("best_f1", "mean"),
            macro_balanced_accuracy_05=("balanced_accuracy_05", "mean"),
            macro_roc_auc=("roc_auc", "mean"),
            macro_pr_auc=("pr_auc", "mean"),
        )
        .sort_values(["macro_mcc_05", "macro_best_mcc", "macro_f1_05"], ascending=False)
    )


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = [[str(value) for value in row] for row in df.to_numpy().tolist()]
    widths = [max([len(col)] + [len(row[idx]) for row in rows]) for idx, col in enumerate(cols)]

    def fmt(values: list[str]) -> str:
        return "| " + " | ".join(str(values[idx]).ljust(widths[idx]) for idx in range(len(cols))) + " |"

    return "\n".join([fmt(cols), "| " + " | ".join("-" * width for width in widths) + " |"] + [fmt(row) for row in rows])


def format_float(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = out[col].map(lambda value: f"{float(value):.4f}")
    return out


def main() -> None:
    args = parse_args()
    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    run_id = f"{safe_slug(args.github_login)}_{timestamp}"
    run_dir = ROOT / "ensemble" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    predictions = aligned_predictions()
    candidate_df = evaluate_candidates(predictions)
    macro_df = macro_summary(candidate_df)

    selected_by_objective_rows = []
    for objective in OBJECTIVES:
        selected = (
            candidate_df.sort_values(["dataset", objective, "mcc_05", "f1_05"], ascending=[True, False, False, False])
            .groupby("dataset")
            .head(1)
        )
        selected = selected.copy()
        selected["selection_objective"] = objective
        selected_by_objective_rows.append(selected)
    selected_by_objective = pd.concat(selected_by_objective_rows, ignore_index=True)

    selected = selected_by_objective[selected_by_objective["selection_objective"].eq(args.selection_objective)].copy()
    selected_preds = selected_predictions(predictions, selected, args.selection_objective)

    candidate_df.to_csv(run_dir / "all_official_like_blend_candidates.csv", index=False)
    macro_df.to_csv(run_dir / "macro_official_like_blend_summary.csv", index=False)
    selected_by_objective.to_csv(run_dir / "panel_best_by_objective.csv", index=False)
    selected.to_csv(run_dir / "selected_panel_blends.csv", index=False)
    selected_preds.to_csv(run_dir / "selected_blend_predictions.csv", index=False)

    payload = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "official_like_oof_probability_blend_search",
        "selection_objective": args.selection_objective,
        "sources": {
            "catboost_single_panel": CATBOOST_SINGLE_RUNS,
            **{source: {"family": family, "run_id": run_id} for source, (family, run_id) in SOURCE_RUNS.items()},
        },
        "candidate_policy": "individual models, pairwise 0.1-step blends, and CatBoost-anchored targeted triples.",
        "objectives": OBJECTIVES,
    }
    (run_dir / "model_params.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    score_cols = [
        "mcc_05",
        "best_mcc",
        "f1_05",
        "best_f1",
        "balanced_accuracy_05",
        "roc_auc",
        "pr_auc",
        "best_mcc_threshold",
    ]
    macro_cols = [
        "macro_mcc_05",
        "macro_best_mcc",
        "macro_f1_05",
        "macro_best_f1",
        "macro_balanced_accuracy_05",
        "macro_roc_auc",
        "macro_pr_auc",
    ]
    notes = f"""# Official-like blend search - {run_id}

## Amaç
Önceki panel blend araması F1@0.5 hedefliydi. Bu koşu aynı OOF kaynaklarını MCC, MCC-threshold, balanced accuracy ve F1 hedeflerine göre tekrar tarar.

Seçim objective: `{args.selection_objective}`

## Seçilen Panel Blendleri
{markdown_table(format_float(selected[['dataset', 'selection_objective', 'blend', *score_cols]], score_cols))}

## Objective Bazında Panel En İyileri
{markdown_table(format_float(selected_by_objective[['dataset', 'selection_objective', 'blend', *score_cols]], score_cols))}

## MCC Makro En İyi Global Blendler
{markdown_table(format_float(macro_df.head(12)[['blend', *macro_cols]], macro_cols))}

## Dosyalar
- `all_official_like_blend_candidates.csv`: tüm adaylar ve MCC/F1/balanced metrics.
- `macro_official_like_blend_summary.csv`: makro MCC odaklı global sıralama.
- `panel_best_by_objective.csv`: panel ve objective bazında en iyi blendler.
- `selected_panel_blends.csv`: bu koşunun seçilen objective'ine göre panel blendleri.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(selected[["dataset", "selection_objective", "blend", *score_cols]].to_string(index=False))
    print(macro_df.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
