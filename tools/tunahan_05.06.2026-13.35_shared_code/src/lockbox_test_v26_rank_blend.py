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


V2_OOF = Path("run2_missing_experiments/v2_c_drop_90_missing/oof_predictions.csv")
V3_OOF = Path("run3_catboost_experiments/v3_05_sqrt_balanced/oof_predictions.csv")
V6_OOF = Path("run6_target_weighted/v6_04_target_weight_soft_depth5/oof_predictions.csv")
V8_OOF = Path("run8_sklearn_tree_models/v8_04_random_forest_balanced/oof_predictions.csv")
V9_OOF = Path("run9_blend_v2_v3_v6_v8/blend_oof_predictions.csv")

OUT_DIR = Path("run33_v26_rank_blend")


V9_WEIGHTS = {
    "MASTER": {"v2": 0.20, "v3": 0.00, "v6": 0.75, "v8": 0.05},
    "KANSER": {"v2": 0.75, "v3": 0.00, "v6": 0.10, "v8": 0.15},
    "PAH": {"v2": 0.00, "v3": 0.00, "v6": 0.35, "v8": 0.65},
    "CFTR": {"v2": 0.75, "v3": 0.05, "v6": 0.05, "v8": 0.15},
}


def load_data():
    key_cols = ["Variant_ID", "Panel", "Label"]

    v2 = pd.read_csv(V2_OOF)[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_v2"}
    )
    v3 = pd.read_csv(V3_OOF)[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_v3"}
    )
    v6 = pd.read_csv(V6_OOF)[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_v6"}
    )
    v8 = pd.read_csv(V8_OOF)[key_cols + ["pathogenic_probability"]].rename(
        columns={"pathogenic_probability": "prob_v8"}
    )
    v9 = pd.read_csv(V9_OOF)[key_cols + ["blend_probability", "blend_label", "threshold"]].rename(
        columns={
            "blend_probability": "prob_v9",
            "blend_label": "label_v9",
            "threshold": "threshold_v9",
        }
    )

    df = v2.merge(v3, on=key_cols, how="inner")
    df = df.merge(v6, on=key_cols, how="inner")
    df = df.merge(v8, on=key_cols, how="inner")
    df = df.merge(v9, on=key_cols, how="inner")

    if len(df) != len(v9):
        raise ValueError("OOF dosyaları birebir eşleşmedi.")

    return df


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
            best_t = float(t)
            best_f1 = float(f1)

    return best_t, best_f1


def add_rank_features(df):
    """
    Test-time senaryoya benzemesi için rank'ler verilen dataframe içinde,
    panel bazında hesaplanır. Label kullanılmaz.
    """
    out = df.copy()

    for col in ["prob_v2", "prob_v3", "prob_v6", "prob_v8"]:
        rank_col = col.replace("prob_", "rank_")
        out[rank_col] = 0.0

        for panel in PANEL_ORDER:
            idx = out["Panel"].astype(str) == panel
            if idx.sum() == 0:
                continue

            out.loc[idx, rank_col] = out.loc[idx, col].rank(
                method="average",
                pct=True,
                ascending=True,
            )

    out["rank_v9_weighted"] = 0.0

    for panel in PANEL_ORDER:
        idx = out["Panel"].astype(str) == panel
        if idx.sum() == 0:
            continue

        w = V9_WEIGHTS[panel]

        out.loc[idx, "rank_v9_weighted"] = (
            w["v2"] * out.loc[idx, "rank_v2"]
            + w["v3"] * out.loc[idx, "rank_v3"]
            + w["v6"] * out.loc[idx, "rank_v6"]
            + w["v8"] * out.loc[idx, "rank_v8"]
        )

    return out


def tune_panel_gamma_threshold(tune_df):
    """
    prob_final = gamma * prob_v9 + (1-gamma) * rank_v9_weighted
    gamma=1 current probability scale
    gamma=0 pure rank blend
    """
    cfg = {}

    tune_rank = add_rank_features(tune_df)

    for panel in PANEL_ORDER:
        p = tune_rank[tune_rank["Panel"] == panel].copy()
        y = p["Label"].astype(int).values
        weights = build_target_weights(p)

        best = None

        for gamma in np.linspace(0.0, 1.0, 21):
            prob = gamma * p["prob_v9"].values + (1.0 - gamma) * p["rank_v9_weighted"].values

            t, _ = best_threshold(y, prob, sample_weight=weights)
            pred = (prob >= t).astype(int)
            m = metric_dict(y, prob, pred, sample_weight=weights)

            cand = {
                "gamma_prob": float(gamma),
                "gamma_rank": float(1.0 - gamma),
                "threshold": float(t),
                "weighted_f1": m["f1"],
                "weighted_mcc": m["mcc"],
            }

            if best is None:
                best = cand
            elif cand["weighted_f1"] > best["weighted_f1"]:
                best = cand
            elif cand["weighted_f1"] == best["weighted_f1"]:
                if cand["weighted_mcc"] > best["weighted_mcc"]:
                    best = cand

        cfg[panel] = best

    return cfg


def apply_v26(df, cfg):
    out = add_rank_features(df)

    probs = []
    preds = []
    thresholds = []
    gamma_probs = []
    gamma_ranks = []

    for _, row in out.iterrows():
        panel = row["Panel"]
        c = cfg[panel]

        prob = c["gamma_prob"] * row["prob_v9"] + c["gamma_rank"] * row["rank_v9_weighted"]
        pred = int(prob >= c["threshold"])

        probs.append(prob)
        preds.append(pred)
        thresholds.append(c["threshold"])
        gamma_probs.append(c["gamma_prob"])
        gamma_ranks.append(c["gamma_rank"])

    out["prob_v26"] = probs
    out["label_v26"] = preds
    out["threshold_v26"] = thresholds
    out["gamma_prob"] = gamma_probs
    out["gamma_rank"] = gamma_ranks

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
    cfg = tune_panel_gamma_threshold(df)
    out = apply_v26(df, cfg)
    result = evaluate(out, "prob_v26", "label_v26")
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

            cfg = tune_panel_gamma_threshold(tune_df)
            lock_v26 = apply_v26(lock_df, cfg)
            v26 = evaluate(lock_v26, "prob_v26", "label_v26")

            rows.append({
                "seed": seed,
                "fold": fold,
                "method": "v26_rank_probability_mix",
                "weighted_f1": v26["weighted"]["f1"],
                "weighted_mcc": v26["weighted"]["mcc"],
                "unweighted_f1": v26["unweighted"]["f1"],
                "unweighted_mcc": v26["unweighted"]["mcc"],
                "weighted_precision": v26["weighted"]["precision"],
                "weighted_recall": v26["weighted"]["recall"],
            })

            for panel, d in cfg.items():
                cfg_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "panel": panel,
                    "gamma_prob": d["gamma_prob"],
                    "gamma_rank": d["gamma_rank"],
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
            gamma_prob_mean=("gamma_prob", "mean"),
            gamma_prob_std=("gamma_prob", "std"),
            gamma_prob_min=("gamma_prob", "min"),
            gamma_prob_max=("gamma_prob", "max"),
            gamma_rank_mean=("gamma_rank", "mean"),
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

    print("\n=== FULL OOF V26 SEARCH ===")
    cfg, result, out = full_oof_search(df)

    for panel, d in cfg.items():
        print(
            f"{panel} | gamma_prob={d['gamma_prob']:.2f}, "
            f"gamma_rank={d['gamma_rank']:.2f}, "
            f"threshold={d['threshold']:.3f}, "
            f"weighted_f1={d['weighted_f1']:.4f}, "
            f"weighted_mcc={d['weighted_mcc']:.4f}"
        )

    print("\nFull OOF weighted:")
    print(json.dumps(result["weighted"], indent=2))

    print("\nFull OOF unweighted:")
    print(json.dumps(result["unweighted"], indent=2))

    out.to_csv(OUT_DIR / "v26_full_oof_predictions.csv", index=False)

    with open(OUT_DIR / "v26_full_oof_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print("\n=== LOCKBOX TEST ===")
    results, cfgs, summary, cfg_summary = lockbox_test(df)

    results.to_csv(OUT_DIR / "v26_lockbox_results_long.csv", index=False)
    cfgs.to_csv(OUT_DIR / "v26_lockbox_configs_long.csv", index=False)
    summary.to_csv(OUT_DIR / "v26_lockbox_summary.csv", index=False)
    cfg_summary.to_csv(OUT_DIR / "v26_config_summary.csv", index=False)

    print("\n=== V26 LOCKBOX SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== V26 CONFIG SUMMARY ===")
    print(cfg_summary.to_string(index=False))

    print("\nKaydedildi:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()