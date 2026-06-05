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


IMPORTANCE_FILES = {
    "v2": Path("run2_final/outputs/feature_importance_v2.csv"),
    "v3": Path("run3_final/outputs/feature_importance_v3.csv"),
    "v6": Path("run6_final/outputs/feature_importance_v6.csv"),
}


def metric_dict(y_true, probs, threshold=0.5, sample_weight=None):
    pred = (probs >= threshold).astype(int)

    return {
        "threshold": float(threshold),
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


def build_target_weights(df, y, strength=1.0):
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_panel = y[idx]

        if y_panel.size == 0:
            continue

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)

        w = weights_for_target_prevalence(y_panel, target_prev)
        weights[idx] = np.power(w, strength)

    return weights


def family(feature):
    if feature.startswith("AL_"):
        return "AL"
    if feature.startswith("EK_") or feature.startswith("EK_num_"):
        return "EK"
    if feature.startswith("AA_") or feature == "AA_pair":
        return "AA"
    if feature.startswith("CAT_"):
        return "CAT"
    if "missing" in feature.lower():
        return "MISSING"
    if feature == "Panel":
        return "PANEL"
    return "OTHER"


def build_stable_feature_ranking():
    frames = []

    for model_name, path in IMPORTANCE_FILES.items():
        df = pd.read_csv(path)
        df = df[["feature", "importance"]].copy()
        df["model"] = model_name

        total = df["importance"].sum()
        df["importance_norm"] = df["importance"] / total if total > 0 else 0

        df["rank"] = df["importance"].rank(ascending=False, method="average")
        frames.append(df)

    all_imp = pd.concat(frames, ignore_index=True)

    summary = (
        all_imp.groupby("feature")
        .agg(
            mean_importance=("importance_norm", "mean"),
            max_importance=("importance_norm", "max"),
            mean_rank=("rank", "mean"),
            seen_count=("model", "nunique"),
        )
        .reset_index()
    )

    # Stabil skor: yüksek ortalama önem + düşük rank + birden çok modelde görünme
    summary["stable_score"] = (
        summary["mean_importance"] * 1000
        + summary["seen_count"] * 0.1
        - summary["mean_rank"] * 0.001
    )

    summary["family"] = summary["feature"].apply(family)
    summary = summary.sort_values("stable_score", ascending=False)

    return summary


def evaluate_oof(df, y, probs):
    eval_weights = build_target_weights(df, y, strength=1.0)

    train_t, train_f1 = best_threshold(y, probs)
    weighted_t, weighted_f1 = best_threshold(y, probs, sample_weight=eval_weights)

    panel_report = {}

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_p = y[idx]
        probs_p = probs[idx]

        if y_p.size == 0:
            continue

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)
        w_p = weights_for_target_prevalence(y_p, target_prev)

        t_p, f1_p = best_threshold(y_p, probs_p, sample_weight=w_p)

        panel_report[panel] = {
            "threshold": t_p,
            "target_weighted_f1": f1_p,
            "target_weighted_metrics": metric_dict(y_p, probs_p, threshold=t_p, sample_weight=w_p),
            "unweighted_metrics": metric_dict(y_p, probs_p, threshold=t_p),
        }

    return {
        "overall_at_0_5": metric_dict(y, probs, threshold=0.5),
        "train_best_threshold": {
            "threshold": train_t,
            "f1": train_f1,
            "metrics": metric_dict(y, probs, threshold=train_t),
        },
        "target_weighted_best_threshold": {
            "threshold": weighted_t,
            "f1": weighted_f1,
            "metrics": metric_dict(y, probs, threshold=weighted_t, sample_weight=eval_weights),
        },
        "panel_report": panel_report,
    }


def run_experiment(df, X, y, cat_cols, selected_features, name, out_dir, n_splits=3, seed=42):
    X_exp = X[selected_features].copy()
    cat_cols_exp = [c for c in cat_cols if c in X_exp.columns]
    cat_idx = [X_exp.columns.get_loc(c) for c in cat_cols_exp]

    groups = df["Variant_ID"].astype(str).values

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    train_weights_all = build_target_weights(df, y, strength=0.5)
    oof = np.zeros(len(df), dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_exp, y, groups), start=1):
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="F1",
            custom_metric=["F1", "MCC", "AUC", "PRAUC", "Precision", "Recall"],
            iterations=500,
            learning_rate=0.035,
            depth=5,
            l2_leaf_reg=14.0,
            random_seed=seed + fold,
            od_type="Iter",
            od_wait=60,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )

        train_pool = Pool(
            X_exp.iloc[tr_idx],
            y[tr_idx],
            cat_features=cat_idx,
            weight=train_weights_all[tr_idx],
        )
        valid_pool = Pool(
            X_exp.iloc[va_idx],
            y[va_idx],
            cat_features=cat_idx,
        )

        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        probs = model.predict_proba(valid_pool)[:, 1]
        oof[va_idx] = probs

        m = metric_dict(y[va_idx], probs, threshold=0.5)
        print(f"{name} | fold {fold} | F1@0.5={m['f1']:.4f} | MCC@0.5={m['mcc']:.4f}")

    result = evaluate_oof(df, y, oof)

    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    oof_df = df[["Variant_ID", "Panel", "Label"]].copy()
    oof_df["pathogenic_probability"] = oof
    oof_df.to_csv(exp_dir / "oof_predictions.csv", index=False)

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    selected_df = pd.DataFrame({"feature": selected_features})
    selected_df["family"] = selected_df["feature"].apply(family)
    selected_df.to_csv(exp_dir / "selected_features.csv", index=False)

    row = {
        "experiment": name,
        "feature_count": len(selected_features),
        "f1_at_0_5": result["overall_at_0_5"]["f1"],
        "mcc_at_0_5": result["overall_at_0_5"]["mcc"],
        "target_weighted_threshold": result["target_weighted_best_threshold"]["threshold"],
        "target_weighted_f1": result["target_weighted_best_threshold"]["f1"],
        "target_weighted_mcc": result["target_weighted_best_threshold"]["metrics"]["mcc"],
        "master_weighted_f1": result["panel_report"]["MASTER"]["target_weighted_f1"],
        "master_weighted_mcc": result["panel_report"]["MASTER"]["target_weighted_metrics"]["mcc"],
        "kanser_weighted_f1": result["panel_report"]["KANSER"]["target_weighted_f1"],
        "pah_weighted_f1": result["panel_report"]["PAH"]["target_weighted_f1"],
        "cftr_weighted_f1": result["panel_report"]["CFTR"]["target_weighted_f1"],
    }

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run23_stable_feature_catboost")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ranking = build_stable_feature_ranking()
    ranking.to_csv(out_dir / "stable_feature_ranking.csv", index=False)

    print("\nTop 30 stable feature:")
    print(ranking.head(30).to_string(index=False))

    print("\nVeriler okunuyor...")
    df = load_train_files(Path(args.data_dir))

    print("Feature engineering uygulanıyor...")
    X, y, cat_cols, _ = prepare_X_y(df)

    missing_rate = X.isna().mean()
    drop90_cols = missing_rate[missing_rate >= 0.90].index.tolist()

    if drop90_cols:
        X = X.drop(columns=drop90_cols)
        cat_cols = [c for c in cat_cols if c in X.columns]

    available = set(X.columns)

    # Özellikle biyolojik ana aileler korunacak şekilde top-k seçiyoruz.
    summary_rows = []

    for k in [50, 80, 120, 160, 220]:
        selected = [f for f in ranking["feature"].tolist() if f in available][:k]

        # Güvenlik: Panel feature varsa k içinde kalsın; yoksa ekleme.
        # Bu model global olduğu için Panel faydalı olabilir ama baskın değil.
        name = f"v15_top{k}_stable_features"

        print("\n====================================")
        print("Deney:", name)
        print("Feature sayısı:", len(selected))
        print("Family dağılımı:")
        print(pd.Series([family(f) for f in selected]).value_counts().to_string())
        print("====================================")

        row = run_experiment(
            df=df,
            X=X,
            y=y,
            cat_cols=cat_cols,
            selected_features=selected,
            name=name,
            out_dir=out_dir,
            n_splits=args.n_splits,
            seed=args.seed,
        )

        summary_rows.append(row)
        print(json.dumps(row, indent=2))

    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(
        ["target_weighted_f1", "target_weighted_mcc"],
        ascending=False,
    )

    summary.to_csv(out_dir / "summary.csv", index=False)

    print("\n========== V15 STABLE FEATURE SUMMARY ==========")
    print(summary.to_string(index=False))
    print(f"\nKaydedildi: {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()