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


V9_OOF = Path("run9_blend_v2_v3_v6_v8/blend_oof_predictions.csv")
SPECIALIST_OOF = Path("run19_panel_specialists/panel_specialist_oof_predictions.csv")
OUT_DIR = Path("run20_v12_v9_plus_panel_specialist")


def build_target_weights(df):
    y = df["Label"].astype(int).values
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_panel = y[idx]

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
            best_t = float(t)
            best_f1 = float(f1)

    return best_t, best_f1


def load_data():
    key_cols = ["Variant_ID", "Panel", "Label"]

    v9 = pd.read_csv(V9_OOF)
    v9 = v9[key_cols + ["blend_probability", "blend_label", "threshold"]].rename(
        columns={
            "blend_probability": "prob_v9",
            "blend_label": "label_v9",
            "threshold": "threshold_v9",
        }
    )

    sp = pd.read_csv(SPECIALIST_OOF)
    sp = sp[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_specialist"}
    )

    df = v9.merge(sp, on=key_cols, how="inner")

    if len(df) != len(v9) or len(df) != len(sp):
        raise ValueError("v9 ve panel-specialist OOF dosyaları birebir eşleşmedi.")

    return df


def tune_panel_blend(tune_df):
    panel_cfg = {}

    for panel in PANEL_ORDER:
        p = tune_df[tune_df["Panel"] == panel].copy()

        y = p["Label"].astype(int).values
        weights = build_target_weights(p)

        best = None

        for alpha_sp in np.linspace(0.0, 1.0, 21):
            prob = alpha_sp * p["prob_specialist"].values + (1.0 - alpha_sp) * p["prob_v9"].values

            threshold, _ = best_threshold(y, prob, sample_weight=weights)
            pred = (prob >= threshold).astype(int)
            m = metric_dict(y, prob, pred, sample_weight=weights)

            candidate = {
                "alpha_specialist": float(alpha_sp),
                "alpha_v9": float(1.0 - alpha_sp),
                "threshold": float(threshold),
                "weighted_f1": m["f1"],
                "weighted_mcc": m["mcc"],
            }

            if best is None:
                best = candidate
            elif candidate["weighted_f1"] > best["weighted_f1"]:
                best = candidate
            elif candidate["weighted_f1"] == best["weighted_f1"]:
                if candidate["weighted_mcc"] > best["weighted_mcc"]:
                    best = candidate

        panel_cfg[panel] = best

    return panel_cfg


def apply_panel_blend(df, cfg):
    out = df.copy()

    probs = []
    preds = []
    thresholds = []
    alpha_sps = []
    alpha_v9s = []

    for _, row in out.iterrows():
        panel = row["Panel"]
        c = cfg[panel]

        prob = c["alpha_specialist"] * row["prob_specialist"] + c["alpha_v9"] * row["prob_v9"]
        pred = int(prob >= c["threshold"])

        probs.append(prob)
        preds.append(pred)
        thresholds.append(c["threshold"])
        alpha_sps.append(c["alpha_specialist"])
        alpha_v9s.append(c["alpha_v9"])

    out["prob_v12"] = probs
    out["label_v12"] = preds
    out["threshold_v12"] = thresholds
    out["alpha_specialist"] = alpha_sps
    out["alpha_v9"] = alpha_v9s

    return out


def evaluate(df, prob_col, pred_col):
    y = df["Label"].astype(int).values
    prob = df[prob_col].values
    pred = df[pred_col].astype(int).values
    weights = build_target_weights(df)

    return {
        "unweighted": metric_dict(y, prob, pred),
        "weighted": metric_dict(y, prob, pred, sample_weight=weights),
    }


def full_oof_search(df):
    cfg = tune_panel_blend(df)
    out = apply_panel_blend(df, cfg)
    result = evaluate(out, "prob_v12", "label_v12")
    return cfg, result, out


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

            current = evaluate(lock_df, "prob_v9", "label_v9")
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

            cfg = tune_panel_blend(tune_df)
            lock_v12 = apply_panel_blend(lock_df, cfg)
            v12 = evaluate(lock_v12, "prob_v12", "label_v12")

            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "v12_v9_plus_panel_specialist",
                "weighted_f1": v12["weighted"]["f1"],
                "weighted_mcc": v12["weighted"]["mcc"],
                "unweighted_f1": v12["unweighted"]["f1"],
                "unweighted_mcc": v12["unweighted"]["mcc"],
                "weighted_precision": v12["weighted"]["precision"],
                "weighted_recall": v12["weighted"]["recall"],
            })

            for panel, d in cfg.items():
                cfg_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "panel": panel,
                    "alpha_specialist": d["alpha_specialist"],
                    "alpha_v9": d["alpha_v9"],
                    "threshold": d["threshold"],
                    "tune_weighted_f1": d["weighted_f1"],
                    "tune_weighted_mcc": d["weighted_mcc"],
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
            alpha_specialist_mean=("alpha_specialist", "mean"),
            alpha_specialist_std=("alpha_specialist", "std"),
            alpha_specialist_min=("alpha_specialist", "min"),
            alpha_specialist_max=("alpha_specialist", "max"),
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

    df = load_data()

    print("\n=== FULL OOF V12 SEARCH ===")
    full_cfg, full_result, full_out = full_oof_search(df)

    for panel, d in full_cfg.items():
        print(
            f"{panel} | alpha_specialist={d['alpha_specialist']:.2f}, "
            f"alpha_v9={d['alpha_v9']:.2f}, "
            f"threshold={d['threshold']:.3f}, "
            f"weighted_f1={d['weighted_f1']:.4f}, "
            f"weighted_mcc={d['weighted_mcc']:.4f}"
        )

    print("\nFull OOF weighted:")
    print(json.dumps(full_result["weighted"], indent=2))

    print("\nFull OOF unweighted:")
    print(json.dumps(full_result["unweighted"], indent=2))

    full_out.to_csv(OUT_DIR / "v12_full_oof_predictions.csv", index=False)

    with open(OUT_DIR / "v12_full_oof_config.json", "w", encoding="utf-8") as f:
        json.dump(full_cfg, f, ensure_ascii=False, indent=2)

    print("\n=== LOCKBOX TEST ===")
    results, cfgs, summary, cfg_summary = lockbox_test(df)

    results.to_csv(OUT_DIR / "v12_lockbox_results_long.csv", index=False)
    cfgs.to_csv(OUT_DIR / "v12_lockbox_configs_long.csv", index=False)
    summary.to_csv(OUT_DIR / "v12_lockbox_summary.csv", index=False)
    cfg_summary.to_csv(OUT_DIR / "v12_lockbox_config_summary.csv", index=False)

    print("\n=== V12 LOCKBOX SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== V12 CONFIG SUMMARY ===")
    print(cfg_summary.to_string(index=False))

    print("\nKaydedildi:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()