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
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from train_catboost_preprocess_experiment import ROOT, best_f1_threshold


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blend OOF predictions from panel model families.")
    parser.add_argument("--github-login", default="seyitkaangunes")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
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
            right_weight = 1.0 - left_weight
            weights = {left: left_weight, right: right_weight}
            label = "+".join(f"{key}:{value:.2f}" for key, value in weights.items())
            candidates.append((label, weights))

    non_primary = [source for source in SOURCES if source != "catboost_single_panel"]
    for second, third in combinations(non_primary, 2):
        for primary_weight in [0.5, 0.6, 0.7, 0.8]:
            remainder = 1.0 - primary_weight
            for second_weight in [remainder / 2.0, remainder * 0.25, remainder * 0.75]:
                third_weight = remainder - second_weight
                weights = {
                    "catboost_single_panel": primary_weight,
                    second: second_weight,
                    third: third_weight,
                }
                label = "+".join(f"{key}:{value:.2f}" for key, value in weights.items())
                candidates.append((label, weights))

    return candidates


def score_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    best_threshold, best_f1 = best_f1_threshold(y_true, y_prob)
    y_pred_05 = y_prob >= 0.5
    y_pred_best = y_prob >= best_threshold
    return {
        "f1_05": float(f1_score(y_true, y_pred_05, zero_division=0)),
        "precision_05": float(precision_score(y_true, y_pred_05, zero_division=0)),
        "recall_05": float(recall_score(y_true, y_pred_05, zero_division=0)),
        "balanced_accuracy_05": float(balanced_accuracy_score(y_true, y_pred_05)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "best_threshold": best_threshold,
        "best_f1": best_f1,
        "precision_best": float(precision_score(y_true, y_pred_best, zero_division=0)),
        "recall_best": float(recall_score(y_true, y_pred_best, zero_division=0)),
        "balanced_accuracy_best": float(balanced_accuracy_score(y_true, y_pred_best)),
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


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = [[str(value) for value in row] for row in df.to_numpy().tolist()]
    widths = [max([len(col)] + [len(row[idx]) for row in rows]) for idx, col in enumerate(cols)]

    def format_row(values: list[str]) -> str:
        return "| " + " | ".join(str(values[idx]).ljust(widths[idx]) for idx in range(len(cols))) + " |"

    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([format_row(cols), separator] + [format_row(row) for row in rows])


def format_scores(df: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in score_cols:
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
    macro_df = (
        candidate_df.groupby("blend", as_index=False)
        .agg(
            macro_f1_05=("f1_05", "mean"),
            macro_best_f1=("best_f1", "mean"),
            macro_balanced_accuracy_05=("balanced_accuracy_05", "mean"),
            macro_roc_auc=("roc_auc", "mean"),
            macro_pr_auc=("pr_auc", "mean"),
        )
        .sort_values(["macro_f1_05", "macro_best_f1"], ascending=False)
    )

    panel_best = (
        candidate_df.sort_values(["dataset", "f1_05", "best_f1", "roc_auc"], ascending=[True, False, False, False])
        .groupby("dataset")
        .head(1)
        .reset_index(drop=True)
    )

    blended_predictions = []
    for _, row in panel_best.iterrows():
        dataset = row["dataset"]
        weights = ast.literal_eval(row["weights_json"])
        group = predictions[predictions["dataset"].eq(dataset)].copy()
        group["blend_y_prob"] = apply_weights(group, weights)
        group["blend"] = row["blend"]
        group["best_threshold"] = row["best_threshold"]
        group["blend_y_pred_05"] = (group["blend_y_prob"] >= 0.5).astype(int)
        group["blend_y_pred_best"] = (group["blend_y_prob"] >= row["best_threshold"]).astype(int)
        blended_predictions.append(group)

    selected_predictions = pd.concat(blended_predictions, ignore_index=True)

    candidate_df.to_csv(run_dir / "all_blend_candidates.csv", index=False)
    macro_df.to_csv(run_dir / "macro_blend_summary.csv", index=False)
    panel_best.to_csv(run_dir / "panel_best_blends.csv", index=False)
    selected_predictions.to_csv(run_dir / "selected_blend_predictions.csv", index=False)

    payload = {
        "model_name": "ensemble",
        "run_id": run_id,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "created_by_github_login": safe_slug(args.github_login),
        "experiment_type": "oof_probability_blend_search",
        "sources": {
            "catboost_single_panel": CATBOOST_SINGLE_RUNS,
            **{source: {"family": family, "run_id": run_id} for source, (family, run_id) in SOURCE_RUNS.items()},
        },
        "candidate_policy": "individual models, pairwise 0.1-step blends, and CatBoost-anchored targeted triples.",
        "selection_policy": "Panel-specific best F1@0.5 on aligned OOF predictions.",
    }
    (run_dir / "model_params.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    score_cols = ["f1_05", "best_f1", "balanced_accuracy_05", "roc_auc", "pr_auc", "best_threshold"]
    macro_cols = ["macro_f1_05", "macro_best_f1", "macro_balanced_accuracy_05", "macro_roc_auc", "macro_pr_auc"]
    notes = f"""# Ensemble blend search - {run_id}

## Amaç
CatBoost panel tek modelleri, CatBoost seed ensemble, XGBoost, ExtraTrees ve RandomForest OOF olasılıklarını karıştırarak panel bazlı en iyi blend ağırlıklarını bulmak.

Bu adım yeni model eğitmez; önceki OOF tahminleri üzerinde ağırlık araması yapar.

## Kaynaklar
- CatBoost panel tek model: `{CATBOOST_SINGLE_RUNS}`
- CatBoost seed ensemble: `catboost/{SOURCE_RUNS['catboost_seed_ensemble'][1]}`
- XGBoost: `xgboost/{SOURCE_RUNS['xgboost'][1]}`
- ExtraTrees: `extratrees/{SOURCE_RUNS['extratrees'][1]}`
- RandomForest: `randomforest/{SOURCE_RUNS['randomforest'][1]}`

## Panel Bazlı Seçilen Blendler
{markdown_table(format_scores(panel_best[['dataset', 'blend', *score_cols]], score_cols))}

## Makro En İyi Blendler
{markdown_table(format_scores(macro_df.head(12)[['blend', *macro_cols]], macro_cols))}

## Dosyalar
- `all_blend_candidates.csv`: tüm aday blend sonuçları.
- `macro_blend_summary.csv`: makro ortalama sıralama.
- `panel_best_blends.csv`: panel bazlı seçilen blendler.
- `selected_blend_predictions.csv`: seçilen blend OOF olasılıkları ve threshold tahminleri.
- `model_params.json`: kaynak run id ve seçim politikası.
"""
    (run_dir / "experiment_notes.md").write_text(notes, encoding="utf-8")

    print(run_dir)
    print(panel_best[["dataset", "blend", *score_cols]].to_string(index=False))
    print(macro_df.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
