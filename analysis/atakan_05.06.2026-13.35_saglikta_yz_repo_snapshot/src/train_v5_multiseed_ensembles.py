import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from train_baseline_catboost import (
    PANEL_ORDER,
    TARGET_TEST_COUNTS,
    load_train_files,
    prepare_X_y,
    weights_for_target_prevalence,
)


CONFIGS = {
    "v5_v2_multiseed": {
        "iterations": 350,
        "learning_rate": 0.05,
        "depth": 4,
        "l2_leaf_reg": 8.0,
        "od_wait": 40,
        "auto_class_weights": "Balanced",
    },
    "v5_v3_multiseed": {
        "iterations": 500,
        "learning_rate": 0.04,
        "depth": 4,
        "l2_leaf_reg": 10.0,
        "od_wait": 60,
        "auto_class_weights": "SqrtBalanced",
    },
}


def metric_dict(y_true, probs, threshold=None, pred=None, sample_weight=None):
    if pred is None:
        pred = (probs >= threshold).astype(int)

    return {
        "f1": float(f1_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "recall": float(recall_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred, sample_weight=sample_weight)),
        "roc_auc": float(roc_auc_score(y_true, probs, sample_weight=sample_weight)),
        "pr_auc": float(average_precision_score(y_true, probs, sample_weight=sample_weight)),
    }


def best_threshold(y, probs, sample_weight=None):
    best_t = 0.5
    best_f1 = -1.0

    for t in np.linspace(0.05, 0.95, 181):
        pred = (probs >= t).astype(int)
        f1 = f1_score(y, pred, sample_weight=sample_weight, zero_division=0)

        if f1 > best_f1:
            best_t = float(t)
            best_f1 = float(f1)

    return best_t, best_f1


def build_target_weights(df, y):
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_panel = y[idx]

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)

        weights[idx] = weights_for_target_prevalence(y_panel, target_prev)

    return weights


def panel_weights(panel, y_panel):
    pos = TARGET_TEST_COUNTS[panel]["pos"]
    neg = TARGET_TEST_COUNTS[panel]["neg"]
    target_prev = pos / (pos + neg)
    return weights_for_target_prevalence(y_panel, target_prev)


def evaluate_oof(df, y, probs, name, out_dir):
    target_weights = build_target_weights(df, y)

    train_t, train_f1 = best_threshold(y, probs)
    weighted_t, weighted_f1 = best_threshold(y, probs, sample_weight=target_weights)

    panel_thresholds = {}

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_p = y[idx]
        probs_p = probs[idx]
        w_p = panel_weights(panel, y_p)

        t_p, f1_p = best_threshold(y_p, probs_p, sample_weight=w_p)

        panel_thresholds[panel] = {
            "threshold": t_p,
            "target_weighted_f1": f1_p,
            "target_weighted_metrics": metric_dict(y_p, probs_p, threshold=t_p, sample_weight=w_p),
            "unweighted_metrics": metric_dict(y_p, probs_p, threshold=t_p),
        }

    result = {
        "experiment": name,
        "overall_at_0_5": metric_dict(y, probs, threshold=0.5),
        "train_best_threshold": {
            "threshold": train_t,
            "f1": train_f1,
            "metrics": metric_dict(y, probs, threshold=train_t),
        },
        "target_weighted_best_threshold": {
            "threshold": weighted_t,
            "f1": weighted_f1,
            "metrics": metric_dict(y, probs, threshold=weighted_t, sample_weight=target_weights),
        },
        "panel_thresholds": panel_thresholds,
    }

    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    oof_df = df[["Variant_ID", "Panel", "Label"]].copy()
    oof_df["pathogenic_probability"] = probs
    oof_df.to_csv(exp_dir / "oof_predictions.csv", index=False)

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    row = {
        "experiment": name,
        "f1_at_0_5": result["overall_at_0_5"]["f1"],
        "precision_at_0_5": result["overall_at_0_5"]["precision"],
        "recall_at_0_5": result["overall_at_0_5"]["recall"],
        "mcc_at_0_5": result["overall_at_0_5"]["mcc"],
        "roc_auc": result["overall_at_0_5"]["roc_auc"],
        "pr_auc": result["overall_at_0_5"]["pr_auc"],
        "train_best_threshold": train_t,
        "train_best_f1": train_f1,
        "target_weighted_best_threshold": weighted_t,
        "target_weighted_best_f1": result["target_weighted_best_threshold"]["f1"],
        "target_weighted_best_mcc": result["target_weighted_best_threshold"]["metrics"]["mcc"],
    }

    return result, row


def train_multiseed_oof(df, X, y, cat_cols, config_name, config, seeds, n_splits, split_seed, out_dir):
    cat_idx = [X.columns.get_loc(c) for c in cat_cols if c in X.columns]

    groups = df["Variant_ID"].astype(str).values

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=split_seed,
    )

    splits = list(cv.split(X, y, groups))

    seed_oofs = []

    for seed in seeds:
        print(f"\n{config_name} | seed {seed} başlıyor...")

        oof = np.zeros(len(df), dtype=float)

        for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
            params = {
                "loss_function": "Logloss",
                "eval_metric": "F1",
                "custom_metric": ["F1", "MCC", "AUC", "PRAUC", "Precision", "Recall"],
                "iterations": config["iterations"],
                "learning_rate": config["learning_rate"],
                "depth": config["depth"],
                "l2_leaf_reg": config["l2_leaf_reg"],
                "random_seed": seed + fold,
                "od_type": "Iter",
                "od_wait": config["od_wait"],
                "verbose": False,
                "allow_writing_files": False,
                "thread_count": -1,
            }

            if config["auto_class_weights"] is not None:
                params["auto_class_weights"] = config["auto_class_weights"]

            model = CatBoostClassifier(**params)

            train_pool = Pool(X.iloc[tr_idx], y[tr_idx], cat_features=cat_idx)
            valid_pool = Pool(X.iloc[va_idx], y[va_idx], cat_features=cat_idx)

            model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

            probs = model.predict_proba(valid_pool)[:, 1]
            oof[va_idx] = probs

            fold_metrics = metric_dict(y[va_idx], probs, threshold=0.5)

            print(
                f"{config_name} | seed {seed} | fold {fold} | "
                f"F1@0.5={fold_metrics['f1']:.4f} | "
                f"MCC@0.5={fold_metrics['mcc']:.4f}"
            )

        seed_oofs.append(oof)

    seed_oofs = np.vstack(seed_oofs)
    mean_oof = seed_oofs.mean(axis=0)

    np.save(out_dir / f"{config_name}_seed_oofs.npy", seed_oofs)

    result, row = evaluate_oof(df, y, mean_oof, config_name, out_dir)

    return mean_oof, result, row


def evaluate_panel_blend(df, y, probs_v2, probs_v3, out_dir):
    rows = []
    panel_best = {}

    print("\n=== MULTISEED PANEL BLEND ARAMASI ===\n")

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_p = y[idx]
        w_p = panel_weights(panel, y_p)

        best = None

        for alpha_v3 in np.linspace(0.0, 1.0, 21):
            probs = alpha_v3 * probs_v3[idx] + (1.0 - alpha_v3) * probs_v2[idx]

            t, f1 = best_threshold(y_p, probs, sample_weight=w_p)
            weighted_metrics = metric_dict(y_p, probs, threshold=t, sample_weight=w_p)
            unweighted_metrics = metric_dict(y_p, probs, threshold=t)

            candidate = {
                "panel": panel,
                "alpha_v3": float(alpha_v3),
                "alpha_v2": float(1.0 - alpha_v3),
                "threshold": float(t),
                "target_weighted_f1": weighted_metrics["f1"],
                "target_weighted_mcc": weighted_metrics["mcc"],
                "unweighted_f1": unweighted_metrics["f1"],
                "unweighted_mcc": unweighted_metrics["mcc"],
                "precision": unweighted_metrics["precision"],
                "recall": unweighted_metrics["recall"],
            }

            if best is None or candidate["target_weighted_f1"] > best["target_weighted_f1"]:
                best = candidate

        panel_best[panel] = best

        blend_probs = best["alpha_v3"] * probs_v3[idx] + best["alpha_v2"] * probs_v2[idx]
        blend_pred = (blend_probs >= best["threshold"]).astype(int)

        p_df = df.loc[idx, ["Variant_ID", "Panel", "Label"]].copy()
        p_df["blend_probability"] = blend_probs
        p_df["blend_label"] = blend_pred
        p_df["threshold"] = best["threshold"]
        p_df["alpha_v3"] = best["alpha_v3"]
        p_df["alpha_v2"] = best["alpha_v2"]
        rows.append(p_df)

        print(
            f"{panel} | "
            f"alpha_v3={best['alpha_v3']:.2f}, "
            f"alpha_v2={best['alpha_v2']:.2f}, "
            f"threshold={best['threshold']:.3f}, "
            f"weighted_f1={best['target_weighted_f1']:.4f}, "
            f"weighted_mcc={best['target_weighted_mcc']:.4f}, "
            f"unweighted_f1={best['unweighted_f1']:.4f}, "
            f"precision={best['precision']:.4f}, "
            f"recall={best['recall']:.4f}"
        )

    blend_df = pd.concat(rows, ignore_index=True)

    y_all = blend_df["Label"].astype(int).values
    probs_all = blend_df["blend_probability"].values
    preds_all = blend_df["blend_label"].values

    weights_all = build_target_weights(blend_df, y_all)

    overall_unweighted = metric_dict(y_all, probs_all, pred=preds_all)
    overall_weighted = metric_dict(y_all, probs_all, pred=preds_all, sample_weight=weights_all)

    result = {
        "experiment": "v5_blend_multiseed",
        "panel_best": panel_best,
        "overall_unweighted": overall_unweighted,
        "overall_target_weighted": overall_weighted,
    }

    exp_dir = out_dir / "v5_blend_multiseed"
    exp_dir.mkdir(parents=True, exist_ok=True)

    blend_df.to_csv(exp_dir / "blend_oof_predictions.csv", index=False)

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    row = {
        "experiment": "v5_blend_multiseed",
        "f1_at_0_5": None,
        "precision_at_0_5": None,
        "recall_at_0_5": None,
        "mcc_at_0_5": None,
        "roc_auc": overall_unweighted["roc_auc"],
        "pr_auc": overall_unweighted["pr_auc"],
        "train_best_threshold": None,
        "train_best_f1": overall_unweighted["f1"],
        "target_weighted_best_threshold": None,
        "target_weighted_best_f1": overall_weighted["f1"],
        "target_weighted_best_mcc": overall_weighted["mcc"],
    }

    return result, row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run5_multiseed")
    parser.add_argument("--seeds", default="42,2026,777")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Veriler okunuyor...")
    df = load_train_files(Path(args.data_dir))

    print("Feature engineering uygulanıyor...")
    X, y, cat_cols, _ = prepare_X_y(df)

    missing_rate = X.isna().mean()
    drop_cols = missing_rate[missing_rate >= 0.90].index.tolist()

    print("Başlangıç feature sayısı:", X.shape[1])
    print("Drop90 silinen feature sayısı:", len(drop_cols))
    print("Drop90 silinen feature'lar:", drop_cols)

    if drop_cols:
        X = X.drop(columns=drop_cols)
        cat_cols = [c for c in cat_cols if c in X.columns]

    print("Final feature sayısı:", X.shape[1])
    print("Seed listesi:", seeds)

    summary_rows = []

    probs_by_config = {}

    for config_name, config in CONFIGS.items():
        print("\n======================================")
        print("Deney:", config_name)
        print("======================================")

        probs, result, row = train_multiseed_oof(
            df=df,
            X=X,
            y=y,
            cat_cols=cat_cols,
            config_name=config_name,
            config=config,
            seeds=seeds,
            n_splits=args.n_splits,
            split_seed=args.split_seed,
            out_dir=out_dir,
        )

        probs_by_config[config_name] = probs
        summary_rows.append(row)

        print("\nDeney özeti:")
        print(json.dumps(row, ensure_ascii=False, indent=2))

    blend_result, blend_row = evaluate_panel_blend(
        df=df,
        y=y,
        probs_v2=probs_by_config["v5_v2_multiseed"],
        probs_v3=probs_by_config["v5_v3_multiseed"],
        out_dir=out_dir,
    )

    summary_rows.append(blend_row)

    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(
        ["target_weighted_best_f1", "target_weighted_best_mcc"],
        ascending=False,
    )

    summary.to_csv(out_dir / "summary.csv", index=False)

    print("\n========== V5 GENEL ÖZET ==========")
    print(summary.to_string(index=False))
    print(f"\nKaydedildi: {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()