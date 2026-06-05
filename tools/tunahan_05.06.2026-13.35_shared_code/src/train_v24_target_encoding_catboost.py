import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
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
    load_train_files,
    prepare_X_y,
    weights_for_target_prevalence,
)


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


def build_eval_weights(df, y):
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


def build_train_weights(df, y, strength=0.5):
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


def fit_te_mapping(values, y, prior, smoothing):
    tmp = pd.DataFrame({
        "value": pd.Series(values).fillna("__MISSING__").astype(str),
        "y": y,
    })

    stats = tmp.groupby("value")["y"].agg(["sum", "count"])
    stats["te"] = (stats["sum"] + smoothing * prior) / (stats["count"] + smoothing)

    return stats["te"].to_dict()


def apply_te_mapping(values, mapping, prior):
    s = pd.Series(values).fillna("__MISSING__").astype(str)
    return s.map(mapping).fillna(prior).astype(float).values


def add_leakage_safe_te_features(X, y, groups, tr_idx, va_idx, te_cols, smoothing=20.0, inner_splits=5, seed=42):
    """
    Outer validation'a leakage yok:
    - validation TE mapping sadece outer train'den öğrenilir.
    - outer train satırları için de inner OOF target encoding kullanılır.
    """
    X_tr = X.iloc[tr_idx].copy()
    X_va = X.iloc[va_idx].copy()

    y_tr = y[tr_idx]
    groups_tr = groups[tr_idx]

    prior = float(np.mean(y_tr))

    # Train tarafı için inner OOF TE
    inner_cv = StratifiedGroupKFold(
        n_splits=inner_splits,
        shuffle=True,
        random_state=seed,
    )

    for col in te_cols:
        te_train = np.zeros(len(X_tr), dtype=float)

        for inner_tr, inner_va in inner_cv.split(X_tr, y_tr, groups_tr):
            mapping = fit_te_mapping(
                X_tr.iloc[inner_tr][col].values,
                y_tr[inner_tr],
                prior=prior,
                smoothing=smoothing,
            )
            te_train[inner_va] = apply_te_mapping(
                X_tr.iloc[inner_va][col].values,
                mapping,
                prior=prior,
            )

        # Validation için mapping tüm outer train'den öğrenilir
        full_mapping = fit_te_mapping(
            X_tr[col].values,
            y_tr,
            prior=prior,
            smoothing=smoothing,
        )

        te_valid = apply_te_mapping(
            X_va[col].values,
            full_mapping,
            prior=prior,
        )

        new_col = f"TE_{col}"
        X_tr[new_col] = te_train
        X_va[new_col] = te_valid

    return X_tr, X_va


def evaluate_oof(df, y, probs):
    eval_weights = build_eval_weights(df, y)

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


def run_experiment(df, X, y, cat_cols, te_cols, config, out_dir, n_splits=3, seed=42):
    name = config["name"]

    groups = df["Variant_ID"].astype(str).values

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    base_train_weights = build_train_weights(
        df,
        y,
        strength=config["target_weight_strength"],
    )

    oof = np.zeros(len(df), dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y, groups), start=1):
        X_tr, X_va = add_leakage_safe_te_features(
            X=X,
            y=y,
            groups=groups,
            tr_idx=tr_idx,
            va_idx=va_idx,
            te_cols=te_cols,
            smoothing=config["smoothing"],
            inner_splits=5,
            seed=seed + fold,
        )

        cat_cols_exp = [c for c in cat_cols if c in X_tr.columns]
        cat_idx = [X_tr.columns.get_loc(c) for c in cat_cols_exp]

        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="F1",
            custom_metric=["F1", "MCC", "AUC", "PRAUC", "Precision", "Recall"],
            iterations=config["iterations"],
            learning_rate=config["learning_rate"],
            depth=config["depth"],
            l2_leaf_reg=config["l2_leaf_reg"],
            random_seed=seed + fold,
            od_type="Iter",
            od_wait=config["od_wait"],
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )

        train_pool = Pool(
            X_tr,
            y[tr_idx],
            cat_features=cat_idx,
            weight=base_train_weights[tr_idx],
        )

        valid_pool = Pool(
            X_va,
            y[va_idx],
            cat_features=cat_idx,
        )

        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

        probs = model.predict_proba(valid_pool)[:, 1]
        oof[va_idx] = probs

        m = metric_dict(y[va_idx], probs, threshold=0.5)
        print(
            f"{name} | fold {fold} | "
            f"F1@0.5={m['f1']:.4f} | MCC@0.5={m['mcc']:.4f}"
        )

    result = evaluate_oof(df, y, oof)

    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    oof_df = df[["Variant_ID", "Panel", "Label"]].copy()
    oof_df["pathogenic_probability"] = oof
    oof_df.to_csv(exp_dir / "oof_predictions.csv", index=False)

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    row = {
        "experiment": name,
        "smoothing": config["smoothing"],
        "te_cols": ",".join(te_cols),
        "te_col_count": len(te_cols),
        "depth": config["depth"],
        "l2_leaf_reg": config["l2_leaf_reg"],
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
    parser.add_argument("--out-dir", default="./run31_target_encoding_catboost")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Veriler okunuyor...")
    df = load_train_files(Path(args.data_dir))

    print("Feature engineering uygulanıyor...")
    X, y, cat_cols, _ = prepare_X_y(df)

    missing_rate = X.isna().mean()
    drop90_cols = missing_rate[missing_rate >= 0.90].index.tolist()

    if drop90_cols:
        X = X.drop(columns=drop90_cols)
        cat_cols = [c for c in cat_cols if c in X.columns]

    # Target encoding için güvenli kategorik kolonlar.
    # Variant_ID ve Label zaten X içinde değil.
    te_cols_base = [c for c in cat_cols if c in X.columns and c != "Panel"]

    # Çok fazla TE eklememek için önce dar, sonra geniş set deniyoruz.
    te_cols_small = [c for c in te_cols_base if c in ["AA_1", "AA_2", "AA_pair", "CAT_1", "CAT_2"]]
    if not te_cols_small:
        te_cols_small = te_cols_base[:5]

    te_cols_full = te_cols_base

    print("Cat cols:", cat_cols)
    print("TE small:", te_cols_small)
    print("TE full:", te_cols_full)

    experiments = [
        {
            "name": "v24_01_te_small_s20",
            "te_cols": te_cols_small,
            "smoothing": 20.0,
            "iterations": 500,
            "learning_rate": 0.035,
            "depth": 5,
            "l2_leaf_reg": 14.0,
            "od_wait": 60,
            "target_weight_strength": 0.5,
        },
        {
            "name": "v24_02_te_small_s50",
            "te_cols": te_cols_small,
            "smoothing": 50.0,
            "iterations": 500,
            "learning_rate": 0.035,
            "depth": 5,
            "l2_leaf_reg": 14.0,
            "od_wait": 60,
            "target_weight_strength": 0.5,
        },
        {
            "name": "v24_03_te_full_s20",
            "te_cols": te_cols_full,
            "smoothing": 20.0,
            "iterations": 500,
            "learning_rate": 0.035,
            "depth": 5,
            "l2_leaf_reg": 14.0,
            "od_wait": 60,
            "target_weight_strength": 0.5,
        },
        {
            "name": "v24_04_te_full_s50",
            "te_cols": te_cols_full,
            "smoothing": 50.0,
            "iterations": 500,
            "learning_rate": 0.035,
            "depth": 5,
            "l2_leaf_reg": 14.0,
            "od_wait": 60,
            "target_weight_strength": 0.5,
        },
    ]

    summary_rows = []

    for config in experiments:
        print("\n====================================")
        print("Deney:", config["name"])
        print("====================================")

        row = run_experiment(
            df=df,
            X=X,
            y=y,
            cat_cols=cat_cols,
            te_cols=config["te_cols"],
            config=config,
            out_dir=out_dir,
            n_splits=args.n_splits,
            seed=args.seed,
        )

        summary_rows.append(row)
        print(json.dumps(row, indent=2))

    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(
        ["target_weighted_f1", "target_weighted_mcc", "master_weighted_f1"],
        ascending=False,
    )

    summary.to_csv(out_dir / "summary.csv", index=False)

    print("\n========== V24 TARGET ENCODING SUMMARY ==========")
    print(summary.to_string(index=False))
    print(f"\nKaydedildi: {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()