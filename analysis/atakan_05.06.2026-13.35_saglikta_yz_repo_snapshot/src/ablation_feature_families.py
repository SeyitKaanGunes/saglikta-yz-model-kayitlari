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


def feature_family(feature: str):
    f = feature.lower()

    if "missing" in f:
        return "missingness"
    if feature.startswith("AL_"):
        return "AL_frequency_population"
    if feature.startswith("EK_") or feature.startswith("EK_num_"):
        return "EK_conservation"
    if feature.startswith("AA_") or feature == "AA_pair":
        return "AA_amino_acid"
    if feature.startswith("CAT_"):
        return "CAT_metadata"
    if feature == "Panel":
        return "panel"
    return "other"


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

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)

        w = weights_for_target_prevalence(y_panel, target_prev)
        w = np.power(w, strength)

        weights[idx] = w

    return weights


def evaluate(df, y, probs):
    target_weights = build_target_weights(df, y, strength=1.0)

    train_t, train_f1 = best_threshold(y, probs)
    weighted_t, weighted_f1 = best_threshold(y, probs, sample_weight=target_weights)

    return {
        "at_0_5": metric_dict(y, probs, threshold=0.5),
        "train_best": {
            "threshold": train_t,
            "f1": train_f1,
            "metrics": metric_dict(y, probs, threshold=train_t),
        },
        "target_weighted_best": {
            "threshold": weighted_t,
            "f1": weighted_f1,
            "metrics": metric_dict(
                y,
                probs,
                threshold=weighted_t,
                sample_weight=target_weights,
            ),
        },
    }


def run_cv(df, X, y, cat_cols, experiment_name, out_dir, n_splits=3, seed=42):
    groups = df["Variant_ID"].astype(str).values

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    cat_idx = [X.columns.get_loc(c) for c in cat_cols if c in X.columns]
    oof = np.zeros(len(df), dtype=float)

    train_weights = build_target_weights(df, y, strength=0.5)

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y, groups), start=1):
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
            X.iloc[tr_idx],
            y[tr_idx],
            cat_features=cat_idx,
            weight=train_weights[tr_idx],
        )
        valid_pool = Pool(
            X.iloc[va_idx],
            y[va_idx],
            cat_features=cat_idx,
        )

        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        probs = model.predict_proba(valid_pool)[:, 1]
        oof[va_idx] = probs

        m = metric_dict(y[va_idx], probs, threshold=0.5)
        print(
            f"{experiment_name} | fold {fold} | "
            f"F1@0.5={m['f1']:.4f} | MCC@0.5={m['mcc']:.4f}"
        )

    result = evaluate(df, y, oof)

    exp_dir = out_dir / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    oof_df = df[["Variant_ID", "Panel", "Label"]].copy()
    oof_df["pathogenic_probability"] = oof
    oof_df.to_csv(exp_dir / "oof_predictions.csv", index=False)

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run11_feature_family_ablation")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Veriler okunuyor...")
    df = load_train_files(Path(args.data_dir))

    print("Feature engineering uygulanıyor...")
    X, y, cat_cols, _ = prepare_X_y(df)

    # Daha önceki en iyi hatla uyumlu olsun diye drop90 koruyoruz.
    missing_rate = X.isna().mean()
    drop90_cols = missing_rate[missing_rate >= 0.90].index.tolist()

    if drop90_cols:
        X = X.drop(columns=drop90_cols)
        cat_cols = [c for c in cat_cols if c in X.columns]

    family_map = {c: feature_family(c) for c in X.columns}

    family_table = pd.DataFrame({
        "feature": list(family_map.keys()),
        "family": list(family_map.values()),
    })
    family_table.to_csv(out_dir / "feature_family_map.csv", index=False)

    print("\nFeature family sayıları:")
    print(family_table["family"].value_counts().to_string())

    experiments = {
        "abl_00_all_features": [],
        "abl_01_drop_AL": ["AL_frequency_population"],
        "abl_02_drop_EK": ["EK_conservation"],
        "abl_03_drop_AA": ["AA_amino_acid"],
        "abl_04_drop_CAT": ["CAT_metadata"],
        "abl_05_drop_missingness": ["missingness"],
        "abl_06_drop_panel": ["panel"],
        "abl_07_only_AL_EK_AA": ["CAT_metadata", "missingness", "panel", "other"],
    }

    summary_rows = []

    for exp_name, families_to_drop in experiments.items():
        print("\n====================================")
        print("Deney:", exp_name)
        print("Düşen aileler:", families_to_drop if families_to_drop else "Yok")
        print("====================================")

        drop_cols = [
            c for c in X.columns
            if family_map[c] in families_to_drop
        ]

        X_exp = X.drop(columns=drop_cols).copy()
        cat_cols_exp = [c for c in cat_cols if c in X_exp.columns]

        print("Feature sayısı:", X_exp.shape[1])
        print("Silinen feature sayısı:", len(drop_cols))

        result = run_cv(
            df=df,
            X=X_exp,
            y=y,
            cat_cols=cat_cols_exp,
            experiment_name=exp_name,
            out_dir=out_dir,
            n_splits=args.n_splits,
            seed=args.seed,
        )

        row = {
            "experiment": exp_name,
            "dropped_families": ",".join(families_to_drop) if families_to_drop else "none",
            "feature_count": X_exp.shape[1],
            "dropped_feature_count": len(drop_cols),
            "f1_at_0_5": result["at_0_5"]["f1"],
            "mcc_at_0_5": result["at_0_5"]["mcc"],
            "train_best_threshold": result["train_best"]["threshold"],
            "train_best_f1": result["train_best"]["f1"],
            "target_weighted_best_threshold": result["target_weighted_best"]["threshold"],
            "target_weighted_best_f1": result["target_weighted_best"]["f1"],
            "target_weighted_best_mcc": result["target_weighted_best"]["metrics"]["mcc"],
            "target_weighted_precision": result["target_weighted_best"]["metrics"]["precision"],
            "target_weighted_recall": result["target_weighted_best"]["metrics"]["recall"],
        }

        summary_rows.append(row)

        print("\nDeney özeti:")
        print(json.dumps(row, ensure_ascii=False, indent=2))

    summary = pd.DataFrame(summary_rows)

    base = summary[summary["experiment"] == "abl_00_all_features"].iloc[0]
    summary["delta_weighted_f1_vs_all"] = (
        summary["target_weighted_best_f1"] - base["target_weighted_best_f1"]
    )
    summary["delta_weighted_mcc_vs_all"] = (
        summary["target_weighted_best_mcc"] - base["target_weighted_best_mcc"]
    )

    summary = summary.sort_values(
        ["target_weighted_best_f1", "target_weighted_best_mcc"],
        ascending=False,
    )

    summary.to_csv(out_dir / "ablation_summary.csv", index=False)

    print("\n========== ABLATION SUMMARY ==========")
    print(summary.to_string(index=False))
    print(f"\nKaydedildi: {out_dir / 'ablation_summary.csv'}")


if __name__ == "__main__":
    main()