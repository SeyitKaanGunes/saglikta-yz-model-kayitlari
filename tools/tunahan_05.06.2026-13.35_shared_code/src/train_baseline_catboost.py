#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TEKNOFEST 2026 Sağlıkta Yapay Zeka - CatBoost Baseline Pipeline

Bu script:
1) YARISMA_TRAIN_*.csv dosyalarını okur
2) Panel bilgisini özellik olarak ekler
3) Basit ama etkili feature engineering uygular
4) Variant_ID gruplu StratifiedGroupKFold ile OOF metrikleri hesaplar
5) Train dağılımı ve resmi test prevalansına göre eşik önerileri üretir
6) Tüm veride final CatBoost modelini eğitir ve kaydeder
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold


PANEL_ORDER = ["MASTER", "KANSER", "PAH", "CFTR"]

# Şartname V2.0'da verilen yaklaşık test dağılımları.
# Label=1 varsayımı: Patojenik, Label=0 varsayımı: Benign
TARGET_TEST_COUNTS = {
    "MASTER": {"pos": 500, "neg": 3000},
    "KANSER": {"pos": 100, "neg": 500},
    "PAH": {"pos": 100, "neg": 250},
    "CFTR": {"pos": 20, "neg": 100},
}


def infer_panel_from_filename(path: Path) -> str:
    name = path.name.upper()
    for panel in PANEL_ORDER:
        if panel in name:
            return panel
    raise ValueError(f"Panel adı dosya adından anlaşılamadı: {path.name}")


def load_train_files(data_dir: Path) -> pd.DataFrame:
    frames = []
    for panel in PANEL_ORDER:
        matches = sorted(data_dir.glob(f"*TRAIN*{panel}*.csv"))
        if not matches:
            raise FileNotFoundError(f"{panel} için TRAIN CSV bulunamadı: {data_dir}")
        path = matches[0]
        df = pd.read_csv(path)
        if "Label" not in df.columns:
            raise ValueError(f"{path.name} içinde Label kolonu yok.")
        if "Variant_ID" not in df.columns:
            raise ValueError(f"{path.name} içinde Variant_ID kolonu yok.")
        df["Panel"] = panel
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Amino asit değişim çifti
    if "AA_1" in out.columns and "AA_2" in out.columns:
        out["AA_pair"] = (
            out["AA_1"].astype("string").fillna("__MISSING__")
            + ">"
            + out["AA_2"].astype("string").fillna("__MISSING__")
        )

    # Genotip benzeri CAT kolonlarından basit birleşik kategoriler
    for a, b, new in [
        ("CAT_3", "CAT_4", "CAT_34_pair"),
        ("CAT_4", "CAT_5", "CAT_45_pair"),
        ("CAT_3", "CAT_5", "CAT_35_pair"),
    ]:
        if a in out.columns and b in out.columns:
            out[new] = (
                out[a].astype("string").fillna("__MISSING__")
                + "|"
                + out[b].astype("string").fillna("__MISSING__")
            )

    # Özellik ailesi bazlı eksiklik ve satır özetleri
    for prefix in ["AL_", "EK_", "CAT_", "AA_"]:
        cols = [c for c in out.columns if c.startswith(prefix)]
        if not cols:
            continue

        clean_prefix = prefix[:-1]
        out[f"{clean_prefix}_missing_count"] = out[cols].isna().sum(axis=1)
        out[f"{clean_prefix}_missing_rate"] = out[cols].isna().mean(axis=1)

        num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(out[c])]
        if num_cols:
            vals = out[num_cols]
            out[f"{clean_prefix}_num_mean"] = vals.mean(axis=1)
            out[f"{clean_prefix}_num_std"] = vals.std(axis=1)
            out[f"{clean_prefix}_num_min"] = vals.min(axis=1)
            out[f"{clean_prefix}_num_max"] = vals.max(axis=1)
            out[f"{clean_prefix}_num_nonzero_count"] = (vals.fillna(0) != 0).sum(axis=1)

    return out


def prepare_X_y(df: pd.DataFrame, feature_cols: List[str] | None = None, cat_cols: List[str] | None = None):
    df_fe = add_engineered_features(df)

    if feature_cols is None:
        feature_cols = [c for c in df_fe.columns if c not in ["Variant_ID", "Label"]]

    X = df_fe.copy()
    for c in feature_cols:
        if c not in X.columns:
            X[c] = np.nan
    X = X[feature_cols].copy()

    if cat_cols is None:
        cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].astype("string").fillna("__MISSING__").astype(str)

    y = None
    if "Label" in df_fe.columns:
        y = df_fe["Label"].astype(int).values

    cat_idx = [X.columns.get_loc(c) for c in cat_cols if c in X.columns]
    return X, y, cat_cols, cat_idx


def metric_dict(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5, sample_weight=None) -> Dict:
    pred = (probs >= threshold).astype(int)

    out = {
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "recall": float(recall_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred, sample_weight=sample_weight)),
    }

    try:
        out["roc_auc"] = float(roc_auc_score(y_true, probs, sample_weight=sample_weight))
    except Exception:
        out["roc_auc"] = None

    try:
        out["pr_auc"] = float(average_precision_score(y_true, probs, sample_weight=sample_weight))
    except Exception:
        out["pr_auc"] = None

    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return out


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray, sample_weight=None) -> Tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        pred = (probs >= t).astype(int)
        f1 = f1_score(y_true, pred, sample_weight=sample_weight, zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def weights_for_target_prevalence(y_true: np.ndarray, target_pos_prev: float) -> np.ndarray:
    y_true = np.asarray(y_true)

    # Boş panel / boş fold durumunda uyarı üretmeden boş ağırlık döndür.
    if y_true.size == 0:
        return np.array([], dtype=float)

    cur_pos_prev = np.mean(y_true == 1)
    cur_neg_prev = 1.0 - cur_pos_prev

    pos_weight = target_pos_prev / cur_pos_prev if cur_pos_prev > 0 else 1.0
    neg_weight = (1.0 - target_pos_prev) / cur_neg_prev if cur_neg_prev > 0 else 1.0

    return np.where(y_true == 1, pos_weight, neg_weight)


def train_cv(df: pd.DataFrame, out_dir: Path, n_splits: int = 3, seed: int = 42):
    X, y, cat_cols, cat_idx = prepare_X_y(df)
    groups = df["Variant_ID"].astype(str).values
    panels = df["Panel"].astype(str).values

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(df), dtype=float)
    fold_metrics = []

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y, groups), start=1):
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="F1",
            custom_metric=["F1", "MCC", "AUC", "PRAUC", "Precision", "Recall"],
            iterations=350,
            learning_rate=0.05,
            depth=4,
            l2_leaf_reg=8.0,
            random_seed=seed + fold,
            od_type="Iter",
            od_wait=40,
            verbose=False,
            allow_writing_files=False,
            auto_class_weights="Balanced",
            thread_count=-1,
        )

        train_pool = Pool(X.iloc[tr_idx], y[tr_idx], cat_features=cat_idx)
        valid_pool = Pool(X.iloc[va_idx], y[va_idx], cat_features=cat_idx)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

        probs = model.predict_proba(valid_pool)[:, 1]
        oof_probs[va_idx] = probs

        md = metric_dict(y[va_idx], probs, threshold=0.5)
        md["fold"] = fold
        md["best_iteration"] = int(model.get_best_iteration() or 0)
        fold_metrics.append(md)

    # Global thresholds
    train_best_t, train_best_f1 = find_best_threshold(y, oof_probs)
    overall = {
        "oof_at_0_5": metric_dict(y, oof_probs, threshold=0.5),
        "oof_best_train_threshold": {
            "threshold": train_best_t,
            "best_f1": train_best_f1,
            "metrics": metric_dict(y, oof_probs, threshold=train_best_t),
        },
    }

    # Panel-specific metrics and thresholds
    panel_report = {}
    for panel in PANEL_ORDER:
        idx = panels == panel
        if idx.sum() == 0:
            continue

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)
        w = weights_for_target_prevalence(y[idx], target_prev)
        weighted_t, weighted_f1 = find_best_threshold(y[idx], oof_probs[idx], sample_weight=w)

        panel_report[panel] = {
            "rows": int(idx.sum()),
            "label_counts": {str(k): int(v) for k, v in pd.Series(y[idx]).value_counts().sort_index().items()},
            "target_test_pos_prevalence": target_prev,
            "metrics_at_0_5": metric_dict(y[idx], oof_probs[idx], threshold=0.5),
            "metrics_at_train_best_global_threshold": metric_dict(y[idx], oof_probs[idx], threshold=train_best_t),
            "target_prevalence_threshold": weighted_t,
            "target_prevalence_weighted_f1": weighted_f1,
            "metrics_at_target_prevalence_threshold_unweighted": metric_dict(y[idx], oof_probs[idx], threshold=weighted_t),
        }

    # Save OOF predictions
    oof_df = df[["Variant_ID", "Panel", "Label"]].copy()
    oof_df["pathogenic_probability"] = oof_probs
    oof_df.to_csv(out_dir / "outputs" / "oof_predictions.csv", index=False)

    report = {
        "fold_metrics": fold_metrics,
        "overall": overall,
        "panel_report": panel_report,
        "feature_count": len(X.columns),
        "categorical_features": cat_cols,
    }
    with open(out_dir / "outputs" / "cv_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return X, y, cat_cols, cat_idx, report


def train_final_model(X: pd.DataFrame, y: np.ndarray, cat_idx: List[int], out_dir: Path, seed: int = 42):
    final_model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="F1",
        custom_metric=["F1", "MCC", "AUC", "PRAUC", "Precision", "Recall"],
        iterations=220,
        learning_rate=0.05,
        depth=4,
        l2_leaf_reg=8.0,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        auto_class_weights="Balanced",
        thread_count=-1,
    )
    pool = Pool(X, y, cat_features=cat_idx)
    final_model.fit(pool)

    model_path = out_dir / "models" / "catboost_all_panels.cbm"
    final_model.save_model(model_path)

    # Feature importance
    fi = pd.DataFrame({
        "feature": X.columns,
        "importance": final_model.get_feature_importance(pool),
    }).sort_values("importance", ascending=False)
    fi.to_csv(out_dir / "outputs" / "feature_importance.csv", index=False)

    return model_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=".", help="YARISMA_TRAIN_*.csv dosyalarının bulunduğu klasör")
    parser.add_argument("--out-dir", type=str, default="./teknofest_baseline_run", help="Çıktı klasörü")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "outputs").mkdir(parents=True, exist_ok=True)

    df = load_train_files(data_dir)

    # Basic EDA summary
    eda = []
    for panel, g in df.groupby("Panel"):
        eda.append({
            "panel": panel,
            "rows": int(len(g)),
            "cols": int(g.shape[1]),
            "label_0": int((g["Label"] == 0).sum()),
            "label_1": int((g["Label"] == 1).sum()),
            "unique_variant_ids": int(g["Variant_ID"].nunique()),
            "duplicate_variant_ids": int(g["Variant_ID"].duplicated().sum()),
            "missing_total_pct": float(g.isna().sum().sum() / (g.shape[0] * g.shape[1]) * 100),
        })
    pd.DataFrame(eda).to_csv(out_dir / "outputs" / "eda_summary.csv", index=False)

    X, y, cat_cols, cat_idx, report = train_cv(df, out_dir, n_splits=args.n_splits, seed=args.seed)
    model_path = train_final_model(X, y, cat_idx, out_dir, seed=args.seed)

    metadata = {
        "model_path": str(model_path),
        "feature_cols": list(X.columns),
        "cat_cols": cat_cols,
        "label_mapping_assumption": {"1": "Patojenik", "0": "Benign"},
        "target_test_counts": TARGET_TEST_COUNTS,
        "thresholds": {
            "global_train_f1_best": report["overall"]["oof_best_train_threshold"]["threshold"],
            "panel_target_prevalence": {
                panel: vals["target_prevalence_threshold"]
                for panel, vals in report["panel_report"].items()
            },
        },
    }
    with open(out_dir / "models" / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n=== Bitti ===")
    print(f"Model: {model_path}")
    print(f"CV raporu: {out_dir / 'outputs' / 'cv_metrics.json'}")
    print(f"OOF tahminleri: {out_dir / 'outputs' / 'oof_predictions.csv'}")
    print("\nOOF @0.5:")
    print(json.dumps(report["overall"]["oof_at_0_5"], ensure_ascii=False, indent=2))
    print("\nOOF train-F1 optimum:")
    print(json.dumps(report["overall"]["oof_best_train_threshold"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
