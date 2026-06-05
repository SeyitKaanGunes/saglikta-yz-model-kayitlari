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
OUT_DIR = Path("run30_v23_prevalence_policy")


def target_prev(panel):
    pos = TARGET_TEST_COUNTS[panel]["pos"]
    neg = TARGET_TEST_COUNTS[panel]["neg"]
    return pos / (pos + neg)


def build_target_weights(df):
    y = df["Label"].astype(int).values
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_panel = y[idx]

        if y_panel.size == 0:
            continue

        weights[idx] = weights_for_target_prevalence(y_panel, target_prev(panel))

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


def evaluate(df, prob_col, pred_col):
    y = df["Label"].astype(int).values
    prob = df[prob_col].values
    pred = df[pred_col].astype(int).values
    weights = build_target_weights(df)

    return {
        "unweighted": metric_dict(y, prob, pred),
        "weighted": metric_dict(y, prob, pred, sample_weight=weights),
    }


def apply_top_rate_policy(df, prob_col, rate_by_panel):
    out = df.copy()
    out["label_v23"] = 0

    for panel in PANEL_ORDER:
        idx = out["Panel"].astype(str) == panel
        p = out.loc[idx].copy()

        if len(p) == 0:
            continue

        rate = float(rate_by_panel[panel])
        rate = max(0.0, min(1.0, rate))

        k = int(round(len(p) * rate))

        if k <= 0:
            continue

        if k >= len(p):
            out.loc[idx, "label_v23"] = 1
            continue

        top_idx = p.sort_values(prob_col, ascending=False).head(k).index
        out.loc[top_idx, "label_v23"] = 1

    return out


def tune_rates(tune_df):
    """
    Her panel için hedef prevalansın kaç katı pozitif tahmin verileceğini seçiyoruz.
    Örn: target_prev MASTER 0.142 ise multiplier 3.0 -> yaklaşık 0.426 pozitif rate.
    """
    rate_cfg = {}
    grid = np.arange(0.5, 5.01, 0.25)

    for panel in PANEL_ORDER:
        p = tune_df[tune_df["Panel"] == panel].copy()
        y = p["Label"].astype(int).values
        weights = build_target_weights(p)
        prob = p["blend_probability"].values

        best = None

        for mult in grid:
            rate = target_prev(panel) * mult
            temp = p.copy()
            temp = apply_top_rate_policy(temp, "blend_probability", {panel: rate})

            pred = temp["label_v23"].astype(int).values
            m = metric_dict(y, prob, pred, sample_weight=weights)

            cand = {
                "multiplier": float(mult),
                "rate": float(min(1.0, rate)),
                "weighted_f1": m["f1"],
                "weighted_mcc": m["mcc"],
                "weighted_precision": m["precision"],
                "weighted_recall": m["recall"],
            }

            if best is None:
                best = cand
            elif cand["weighted_f1"] > best["weighted_f1"]:
                best = cand
            elif cand["weighted_f1"] == best["weighted_f1"]:
                if cand["weighted_mcc"] > best["weighted_mcc"]:
                    best = cand

        rate_cfg[panel] = best

    return rate_cfg


def cfg_to_rate_by_panel(cfg):
    return {panel: d["rate"] for panel, d in cfg.items()}


def full_oof_search(df):
    cfg = tune_rates(df)
    rate_by_panel = cfg_to_rate_by_panel(cfg)

    out = apply_top_rate_policy(df, "blend_probability", rate_by_panel)
    result = evaluate(out, "blend_probability", "label_v23")

    return cfg, result, out


def lockbox_test(df):
    groups = df["Variant_ID"].astype(str).values
    strat_y = df["Panel"].astype(str) + "_" + df["Label"].astype(str)

    seeds = [42, 2026, 777, 123, 999]
    n_splits = 3

    rows = []
    cfg_rows = []

    for seed in seeds:
        cv = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )

        for fold, (tune_idx, lock_idx) in enumerate(cv.split(df, strat_y, groups), start=1):
            tune_df = df.iloc[tune_idx].copy()
            lock_df = df.iloc[lock_idx].copy()

            # current v9
            current = evaluate(lock_df, "blend_probability", "blend_label")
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

            # v23 tuned prevalence policy
            cfg = tune_rates(tune_df)
            rate_by_panel = cfg_to_rate_by_panel(cfg)

            lock_v23 = apply_top_rate_policy(lock_df, "blend_probability", rate_by_panel)
            v23 = evaluate(lock_v23, "blend_probability", "label_v23")

            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "v23_prevalence_policy",
                "weighted_f1": v23["weighted"]["f1"],
                "weighted_mcc": v23["weighted"]["mcc"],
                "unweighted_f1": v23["unweighted"]["f1"],
                "unweighted_mcc": v23["unweighted"]["mcc"],
                "weighted_precision": v23["weighted"]["precision"],
                "weighted_recall": v23["weighted"]["recall"],
            })

            for panel, d in cfg.items():
                cfg_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "panel": panel,
                    "target_prev": target_prev(panel),
                    "multiplier": d["multiplier"],
                    "rate": d["rate"],
                    "tune_weighted_f1": d["weighted_f1"],
                    "tune_weighted_mcc": d["weighted_mcc"],
                    "tune_weighted_precision": d["weighted_precision"],
                    "tune_weighted_recall": d["weighted_recall"],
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
        .groupby("panel")
        .agg(
            target_prev_mean=("target_prev", "mean"),
            multiplier_mean=("multiplier", "mean"),
            multiplier_std=("multiplier", "std"),
            multiplier_min=("multiplier", "min"),
            multiplier_max=("multiplier", "max"),
            rate_mean=("rate", "mean"),
            rate_std=("rate", "std"),
            rate_min=("rate", "min"),
            rate_max=("rate", "max"),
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

    print("\n=== FULL OOF V23 SEARCH ===")
    cfg, result, out = full_oof_search(df)

    for panel, d in cfg.items():
        print(
            f"{panel} | target_prev={target_prev(panel):.4f}, "
            f"multiplier={d['multiplier']:.2f}, "
            f"rate={d['rate']:.4f}, "
            f"weighted_f1={d['weighted_f1']:.4f}, "
            f"weighted_mcc={d['weighted_mcc']:.4f}"
        )

    print("\nFull OOF weighted:")
    print(json.dumps(result["weighted"], indent=2))

    print("\nFull OOF unweighted:")
    print(json.dumps(result["unweighted"], indent=2))

    out.to_csv(OUT_DIR / "v23_full_oof_predictions.csv", index=False)

    with open(OUT_DIR / "v23_full_oof_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print("\n=== LOCKBOX TEST ===")
    results, cfgs, summary, cfg_summary = lockbox_test(df)

    results.to_csv(OUT_DIR / "v23_lockbox_results_long.csv", index=False)
    cfgs.to_csv(OUT_DIR / "v23_lockbox_configs_long.csv", index=False)
    summary.to_csv(OUT_DIR / "v23_lockbox_summary.csv", index=False)
    cfg_summary.to_csv(OUT_DIR / "v23_config_summary.csv", index=False)

    print("\n=== V23 LOCKBOX SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== V23 CONFIG SUMMARY ===")
    print(cfg_summary.to_string(index=False))

    print("\nKaydedildi:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()