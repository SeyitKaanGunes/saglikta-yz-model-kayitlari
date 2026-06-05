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


def metric_dict(y_true, probs, threshold=0.5, sample_weight=None):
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

    return out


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


def panel_target_weights(panel, y):
    pos = TARGET_TEST_COUNTS[panel]["pos"]
    neg = TARGET_TEST_COUNTS[panel]["neg"]
    target_prev = pos / (pos + neg)

    return weights_for_target_prevalence(y, target_prev)


def build_global_target_weights(df):
    y = df["Label"].astype(int).values
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        weights[idx] = panel_target_weights(panel, y[idx])

    return weights


def evaluate_global(df, probs):
    y = df["Label"].astype(int).values
    weights = build_global_target_weights(df)

    t_unweighted, f1_unweighted = best_threshold(y, probs)
    t_weighted, f1_weighted = best_threshold(y, probs, sample_weight=weights)

    return {
        "at_0_5": metric_dict(y, probs, threshold=0.5),
        "train_best": {
            "threshold": t_unweighted,
            "f1": f1_unweighted,
            "metrics": metric_dict(y, probs, threshold=t_unweighted),
        },
        "target_weighted_best": {
            "threshold": t_weighted,
            "f1": f1_weighted,
            "metrics": metric_dict(y, probs, threshold=t_weighted, sample_weight=weights),
        },
    }


def evaluate_panel(panel, y, probs):
    weights = panel_target_weights(panel, y)

    t_unweighted, f1_unweighted = best_threshold(y, probs)
    t_weighted, f1_weighted = best_threshold(y, probs, sample_weight=weights)

    return {
        "panel": panel,
        "rows": int(len(y)),
        "label_pos": int(y.sum()),
        "label_neg": int((1 - y).sum()),
        "at_0_5": metric_dict(y, probs, threshold=0.5),
        "train_best": {
            "threshold": t_unweighted,
            "f1": f1_unweighted,
            "metrics": metric_dict(y, probs, threshold=t_unweighted),
        },
        "target_weighted_best": {
            "threshold": t_weighted,
            "f1": f1_weighted,
            "metrics": metric_dict(y, probs, threshold=t_weighted, sample_weight=weights),
        },
    }


def train_panel_oof(panel, df_panel, X_panel, y_panel, cat_cols, seed=42, n_splits=3):
    groups = df_panel["Variant_ID"].astype(str).values

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    cat_idx = [X_panel.columns.get_loc(c) for c in cat_cols if c in X_panel.columns]

    oof = np.zeros(len(df_panel), dtype=float)

    # Panel içinde final prevalansını yumuşak şekilde hissettiriyoruz.
    train_weights_all = np.power(panel_target_weights(panel, y_panel), 0.5)

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_panel, y_panel, groups), start=1):
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="F1",
            custom_metric=["F1", "MCC", "AUC", "PRAUC", "Precision", "Recall"],
            iterations=450,
            learning_rate=0.035,
            depth=4,
            l2_leaf_reg=12.0,
            random_seed=seed + fold,
            od_type="Iter",
            od_wait=60,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )

        train_pool = Pool(
            X_panel.iloc[tr_idx],
            y_panel[tr_idx],
            cat_features=cat_idx,
            weight=train_weights_all[tr_idx],
        )
        valid_pool = Pool(
            X_panel.iloc[va_idx],
            y_panel[va_idx],
            cat_features=cat_idx,
        )

        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

        probs = model.predict_proba(valid_pool)[:, 1]
        oof[va_idx] = probs

        m = metric_dict(y_panel[va_idx], probs, threshold=0.5)
        print(
            f"{panel} | fold {fold} | "
            f"F1@0.5={m['f1']:.4f} | MCC@0.5={m['mcc']:.4f}"
        )

    return oof


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run19_panel_specialists")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Veriler okunuyor...")
    df = load_train_files(Path(args.data_dir))

    print("Feature engineering uygulanıyor...")
    X, y, cat_cols, _ = prepare_X_y(df)

    # v9 hattıyla uyum için drop90.
    missing_rate = X.isna().mean()
    drop90_cols = missing_rate[missing_rate >= 0.90].index.tolist()

    if drop90_cols:
        X = X.drop(columns=drop90_cols)
        cat_cols = [c for c in cat_cols if c in X.columns]

    # Panel-specialist modelde Panel feature'ını kullanmıyoruz.
    if "Panel" in X.columns:
        X = X.drop(columns=["Panel"])
        cat_cols = [c for c in cat_cols if c != "Panel"]

    print("Final feature sayısı:", X.shape[1])
    print("Kategorik kolon sayısı:", len(cat_cols))

    all_oof_parts = []
    panel_results = []

    for panel in PANEL_ORDER:
        print("\n====================================")
        print("Panel specialist:", panel)
        print("====================================")

        idx = df["Panel"].astype(str).values == panel

        df_panel = df.loc[idx].copy().reset_index(drop=True)
        X_panel = X.loc[idx].copy().reset_index(drop=True)
        y_panel = y[idx]

        probs = train_panel_oof(
            panel=panel,
            df_panel=df_panel,
            X_panel=X_panel,
            y_panel=y_panel,
            cat_cols=cat_cols,
            seed=args.seed,
            n_splits=args.n_splits,
        )

        result = evaluate_panel(panel, y_panel, probs)
        panel_results.append(result)

        oof_part = df_panel[["Variant_ID", "Panel", "Label"]].copy()
        oof_part["pathogenic_probability"] = probs
        all_oof_parts.append(oof_part)

        print("\nPanel sonuç:")
        print(json.dumps({
            "panel": panel,
            "target_weighted_threshold": result["target_weighted_best"]["threshold"],
            "target_weighted_f1": result["target_weighted_best"]["f1"],
            "target_weighted_mcc": result["target_weighted_best"]["metrics"]["mcc"],
            "f1_at_0_5": result["at_0_5"]["f1"],
            "mcc_at_0_5": result["at_0_5"]["mcc"],
        }, indent=2))

    oof_all = pd.concat(all_oof_parts, ignore_index=True)
    oof_all.to_csv(out_dir / "panel_specialist_oof_predictions.csv", index=False)

    # Global değerlendirme
    global_result = evaluate_global(
        oof_all,
        oof_all["pathogenic_probability"].values,
    )

    with open(out_dir / "panel_specialist_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "panel_results": panel_results,
            "global_result": global_result,
            "drop90_cols": drop90_cols,
            "note": "Panel-specialist CatBoost OOF results. Panel feature removed.",
        }, f, ensure_ascii=False, indent=2)

    summary_rows = []

    for r in panel_results:
        summary_rows.append({
            "panel": r["panel"],
            "rows": r["rows"],
            "label_pos": r["label_pos"],
            "label_neg": r["label_neg"],
            "f1_at_0_5": r["at_0_5"]["f1"],
            "mcc_at_0_5": r["at_0_5"]["mcc"],
            "target_weighted_threshold": r["target_weighted_best"]["threshold"],
            "target_weighted_f1": r["target_weighted_best"]["f1"],
            "target_weighted_mcc": r["target_weighted_best"]["metrics"]["mcc"],
            "target_weighted_precision": r["target_weighted_best"]["metrics"]["precision"],
            "target_weighted_recall": r["target_weighted_best"]["metrics"]["recall"],
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "panel_specialist_summary.csv", index=False)

    print("\n========== PANEL SPECIALIST SUMMARY ==========")
    print(summary.to_string(index=False))

    print("\n========== GLOBAL RESULT ==========")
    print(json.dumps({
        "target_weighted_threshold": global_result["target_weighted_best"]["threshold"],
        "target_weighted_f1": global_result["target_weighted_best"]["f1"],
        "target_weighted_mcc": global_result["target_weighted_best"]["metrics"]["mcc"],
        "f1_at_0_5": global_result["at_0_5"]["f1"],
        "mcc_at_0_5": global_result["at_0_5"]["mcc"],
    }, indent=2))

    print("\nKaydedildi:")
    print(out_dir / "panel_specialist_oof_predictions.csv")
    print(out_dir / "panel_specialist_summary.csv")
    print(out_dir / "panel_specialist_metrics.json")


if __name__ == "__main__":
    main()