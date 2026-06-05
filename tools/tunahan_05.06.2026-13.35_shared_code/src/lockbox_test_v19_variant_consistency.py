import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)

from train_baseline_catboost import (
    PANEL_ORDER,
    TARGET_TEST_COUNTS,
    weights_for_target_prevalence,
)


INPUT = Path("run9_blend_v2_v3_v6_v8/blend_oof_predictions.csv")
OUT_DIR = Path("run27_v19_variant_consistency")

CURRENT_THRESHOLDS = {
    "MASTER": 0.585,
    "KANSER": 0.725,
    "PAH": 0.690,
    "CFTR": 0.570,
}


def build_target_weights(df):
    y = df["Label"].astype(int).values
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_panel = y[idx]

        if y_panel.size == 0:
            continue

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)

        weights[idx] = weights_for_target_prevalence(y_panel, target_prev)

    return weights


def metric_dict(y, prob, pred, sample_weight=None):
    return {
        "f1": float(f1_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "recall": float(recall_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred, sample_weight=sample_weight)),
        "roc_auc": float(roc_auc_score(y, prob, sample_weight=sample_weight)),
        "pr_auc": float(average_precision_score(y, prob, sample_weight=sample_weight)),
    }


def best_threshold(y, prob, sample_weight=None):
    best_t = 0.5
    best_f1 = -1.0

    for t in np.linspace(0.05, 0.95, 181):
        pred = (prob >= t).astype(int)
        f1 = f1_score(y, pred, sample_weight=sample_weight, zero_division=0)

        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)

    return best_t, best_f1


def apply_current_thresholds(df, prob_col):
    pred = np.zeros(len(df), dtype=int)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        pred[idx] = (df.loc[idx, prob_col].values >= CURRENT_THRESHOLDS[panel]).astype(int)

    return pred


def tune_panel_thresholds(df, prob_col):
    thresholds = {}

    for panel in PANEL_ORDER:
        p = df[df["Panel"] == panel].copy()
        y = p["Label"].astype(int).values
        prob = p[prob_col].values
        weights = build_target_weights(p)

        t, _ = best_threshold(y, prob, sample_weight=weights)
        thresholds[panel] = t

    return thresholds


def apply_panel_thresholds(df, prob_col, thresholds):
    pred = np.zeros(len(df), dtype=int)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        pred[idx] = (df.loc[idx, prob_col].values >= thresholds[panel]).astype(int)

    return pred


def add_variant_consistency_probability(df, lambda_by_panel, mode="mean"):
    out = df.copy()

    if mode == "mean":
        group_prob = out.groupby("Variant_ID")["blend_probability"].transform("mean")
    elif mode == "max":
        group_prob = out.groupby("Variant_ID")["blend_probability"].transform("max")
    elif mode == "median":
        group_prob = out.groupby("Variant_ID")["blend_probability"].transform("median")
    else:
        raise ValueError(mode)

    duplicated = out["Variant_ID"].duplicated(keep=False)

    adjusted = out["blend_probability"].copy()

    for panel in PANEL_ORDER:
        idx = (out["Panel"].astype(str).values == panel) & duplicated.values
        lam = lambda_by_panel.get(panel, 0.0)
        adjusted.loc[idx] = (
            (1.0 - lam) * out.loc[idx, "blend_probability"]
            + lam * group_prob.loc[idx]
        )

    out["prob_v19"] = adjusted
    return out


def evaluate(df, prob_col, pred):
    y = df["Label"].astype(int).values
    prob = df[prob_col].values
    weights = build_target_weights(df)

    return {
        "unweighted": metric_dict(y, prob, pred),
        "weighted": metric_dict(y, prob, pred, sample_weight=weights),
    }


def tune_lambdas_and_thresholds(tune_df, mode):
    best_cfg = {}

    # Her panel için lambda ayrı seçilecek.
    for panel in PANEL_ORDER:
        best = None

        for lam in np.linspace(0.0, 1.0, 11):
            lambda_by_panel = {p: 0.0 for p in PANEL_ORDER}
            lambda_by_panel[panel] = float(lam)

            temp = add_variant_consistency_probability(tune_df, lambda_by_panel, mode=mode)

            p = temp[temp["Panel"] == panel].copy()
            y = p["Label"].astype(int).values
            prob = p["prob_v19"].values
            weights = build_target_weights(p)

            t, _ = best_threshold(y, prob, sample_weight=weights)
            pred = (prob >= t).astype(int)
            m = metric_dict(y, prob, pred, sample_weight=weights)

            cand = {
                "lambda": float(lam),
                "threshold": float(t),
                "weighted_f1": m["f1"],
                "weighted_mcc": m["mcc"],
            }

            if best is None:
                best = cand
            elif cand["weighted_f1"] > best["weighted_f1"]:
                best = cand
            elif cand["weighted_f1"] == best["weighted_f1"] and cand["weighted_mcc"] > best["weighted_mcc"]:
                best = cand

        best_cfg[panel] = best

    lambda_by_panel = {panel: d["lambda"] for panel, d in best_cfg.items()}
    thresholds = {panel: d["threshold"] for panel, d in best_cfg.items()}

    return lambda_by_panel, thresholds, best_cfg


def full_oof_search(df):
    rows = []

    for mode in ["mean", "median", "max"]:
        lambda_by_panel, thresholds, best_cfg = tune_lambdas_and_thresholds(df, mode=mode)
        temp = add_variant_consistency_probability(df, lambda_by_panel, mode=mode)
        pred = apply_panel_thresholds(temp, "prob_v19", thresholds)
        result = evaluate(temp, "prob_v19", pred)

        rows.append({
            "mode": mode,
            "lambda_by_panel": lambda_by_panel,
            "thresholds": thresholds,
            "best_cfg": best_cfg,
            "weighted": result["weighted"],
            "unweighted": result["unweighted"],
        })

    rows = sorted(rows, key=lambda x: (x["weighted"]["f1"], x["weighted"]["mcc"]), reverse=True)
    return rows


def lockbox_test(df):
    groups = df["Variant_ID"].astype(str).values
    strat_y = df["Panel"].astype(str) + "_" + df["Label"].astype(str)

    seeds = [42, 2026, 777, 123, 999]
    n_splits = 3

    rows = []
    cfg_rows = []

    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

        for fold, (tune_idx, lock_idx) in enumerate(cv.split(df, strat_y, groups), start=1):
            tune_df = df.iloc[tune_idx].copy()
            lock_df = df.iloc[lock_idx].copy()

            # current v9
            current_pred = lock_df["blend_label"].astype(int).values
            current = evaluate(lock_df, "blend_probability", current_pred)

            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "current_v9",
                "weighted_f1": current["weighted"]["f1"],
                "weighted_mcc": current["weighted"]["mcc"],
                "unweighted_f1": current["unweighted"]["f1"],
                "unweighted_mcc": current["unweighted"]["mcc"],
                "weighted_precision": current["weighted"]["precision"],
                "weighted_recall": current["weighted"]["recall"],
            })

            for mode in ["mean", "median", "max"]:
                lambda_by_panel, thresholds, best_cfg = tune_lambdas_and_thresholds(tune_df, mode=mode)

                lock_temp = add_variant_consistency_probability(lock_df, lambda_by_panel, mode=mode)
                pred = apply_panel_thresholds(lock_temp, "prob_v19", thresholds)
                result = evaluate(lock_temp, "prob_v19", pred)

                rows.append({
                    "seed": seed,
                    "fold": fold,
                    "method": f"v19_variant_consistency_{mode}",
                    "weighted_f1": result["weighted"]["f1"],
                    "weighted_mcc": result["weighted"]["mcc"],
                    "unweighted_f1": result["unweighted"]["f1"],
                    "unweighted_mcc": result["unweighted"]["mcc"],
                    "weighted_precision": result["weighted"]["precision"],
                    "weighted_recall": result["weighted"]["recall"],
                })

                for panel in PANEL_ORDER:
                    cfg_rows.append({
                        "seed": seed,
                        "fold": fold,
                        "mode": mode,
                        "panel": panel,
                        "lambda": lambda_by_panel[panel],
                        "threshold": thresholds[panel],
                        "tune_weighted_f1": best_cfg[panel]["weighted_f1"],
                        "tune_weighted_mcc": best_cfg[panel]["weighted_mcc"],
                    })

    results = pd.DataFrame(rows)
    cfgs = pd.DataFrame(cfg_rows)

    summary = (
        results
        .groupby("method")
        .agg(
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
            weighted_mcc_mean=("weighted_mcc", "mean"),
            weighted_mcc_std=("weighted_mcc", "std"),
            unweighted_f1_mean=("unweighted_f1", "mean"),
            unweighted_mcc_mean=("unweighted_mcc", "mean"),
            weighted_precision_mean=("weighted_precision", "mean"),
            weighted_recall_mean=("weighted_recall", "mean"),
        )
        .reset_index()
        .sort_values(["weighted_f1_mean", "weighted_mcc_mean"], ascending=False)
    )

    cfg_summary = (
        cfgs
        .groupby(["mode", "panel"])
        .agg(
            lambda_mean=("lambda", "mean"),
            lambda_std=("lambda", "std"),
            lambda_min=("lambda", "min"),
            lambda_max=("lambda", "max"),
            threshold_mean=("threshold", "mean"),
            threshold_std=("threshold", "std"),
            threshold_min=("threshold", "min"),
            threshold_max=("threshold", "max"),
        )
        .reset_index()
    )

    return results, cfgs, summary, cfg_summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)

    required = ["Variant_ID", "Panel", "Label", "blend_probability", "blend_label", "threshold"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar: {missing}")

    dup_count = int(df["Variant_ID"].duplicated(keep=False).sum())
    print("Toplam satır:", len(df))
    print("Duplicate Variant_ID satır sayısı:", dup_count)

    print("\n=== FULL OOF V19 SEARCH ===")
    full_results = full_oof_search(df)

    for r in full_results:
        print("\nMode:", r["mode"])
        print("lambda_by_panel:", r["lambda_by_panel"])
        print("thresholds:", r["thresholds"])
        print("weighted:", json.dumps(r["weighted"], indent=2))
        print("unweighted:", json.dumps(r["unweighted"], indent=2))

    with open(OUT_DIR / "v19_full_oof_results.json", "w", encoding="utf-8") as f:
        json.dump(full_results, f, ensure_ascii=False, indent=2)

    print("\n=== LOCKBOX TEST ===")
    results, cfgs, summary, cfg_summary = lockbox_test(df)

    results.to_csv(OUT_DIR / "v19_lockbox_results_long.csv", index=False)
    cfgs.to_csv(OUT_DIR / "v19_configs_long.csv", index=False)
    summary.to_csv(OUT_DIR / "v19_lockbox_summary.csv", index=False)
    cfg_summary.to_csv(OUT_DIR / "v19_config_summary.csv", index=False)

    print("\n=== V19 LOCKBOX SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== V19 CONFIG SUMMARY ===")
    print(cfg_summary.to_string(index=False))

    print("\nKaydedildi:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()