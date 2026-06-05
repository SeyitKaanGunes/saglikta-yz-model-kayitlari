import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from train_baseline_catboost import (
    PANEL_ORDER,
    TARGET_TEST_COUNTS,
    load_train_files,
    prepare_X_y,
    weights_for_target_prevalence,
)


def metric_dict(y_true, probs, threshold=0.5, pred=None, sample_weight=None):
    if pred is None:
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


def make_preprocessor(X, cat_cols):
    cat_cols = [c for c in cat_cols if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )

    return preprocessor, num_cols, cat_cols


def evaluate_oof(df, y, probs):
    target_weights = build_target_weights(df, y, strength=1.0)

    train_t, train_f1 = best_threshold(y, probs)
    weighted_t, weighted_f1 = best_threshold(y, probs, sample_weight=target_weights)

    panel_thresholds = {}

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_p = y[idx]
        probs_p = probs[idx]

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)
        w_p = weights_for_target_prevalence(y_p, target_prev)

        t_p, f1_p = best_threshold(y_p, probs_p, sample_weight=w_p)

        panel_thresholds[panel] = {
            "threshold": t_p,
            "target_weighted_f1": f1_p,
            "target_weighted_metrics": metric_dict(y_p, probs_p, threshold=t_p, sample_weight=w_p),
            "unweighted_metrics": metric_dict(y_p, probs_p, threshold=t_p),
        }

    result = {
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

    return result


def make_model(config, seed):
    if config["model_type"] == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"],
            min_samples_split=config["min_samples_split"],
            max_features=config["max_features"],
            class_weight=config["class_weight"],
            random_state=seed,
            n_jobs=-1,
            bootstrap=False,
        )

    if config["model_type"] == "random_forest":
        return RandomForestClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"],
            min_samples_split=config["min_samples_split"],
            max_features=config["max_features"],
            class_weight=config["class_weight"],
            random_state=seed,
            n_jobs=-1,
            bootstrap=True,
        )

    raise ValueError(f"Bilinmeyen model_type: {config['model_type']}")


def run_experiment(df, X, y, cat_cols, config, out_dir, n_splits=3, seed=42):
    name = config["name"]

    groups = df["Variant_ID"].astype(str).values

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    oof = np.zeros(len(df), dtype=float)

    target_weights_soft = build_target_weights(
        df,
        y,
        strength=config.get("weight_strength", 0.0),
    )

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y, groups), start=1):
        X_train = X.iloc[tr_idx].copy()
        X_valid = X.iloc[va_idx].copy()

        y_train = y[tr_idx]
        y_valid = y[va_idx]

        preprocessor, _, _ = make_preprocessor(X_train, cat_cols)
        clf = make_model(config, seed + fold)

        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("clf", clf),
            ]
        )

        fit_kwargs = {}
        if config.get("use_sample_weight", False):
            fit_kwargs["clf__sample_weight"] = target_weights_soft[tr_idx]

        pipe.fit(X_train, y_train, **fit_kwargs)

        probs = pipe.predict_proba(X_valid)[:, 1]
        oof[va_idx] = probs

        m = metric_dict(y_valid, probs, threshold=0.5)

        print(
            f"{name} | fold {fold} | "
            f"F1@0.5={m['f1']:.4f} | "
            f"MCC@0.5={m['mcc']:.4f} | "
            f"AUC={m['roc_auc']:.4f}"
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
        "model_type": config["model_type"],
        "class_weight": str(config["class_weight"]),
        "use_sample_weight": config.get("use_sample_weight", False),
        "weight_strength": config.get("weight_strength", 0.0),
        "f1_at_0_5": result["overall_at_0_5"]["f1"],
        "precision_at_0_5": result["overall_at_0_5"]["precision"],
        "recall_at_0_5": result["overall_at_0_5"]["recall"],
        "mcc_at_0_5": result["overall_at_0_5"]["mcc"],
        "roc_auc": result["overall_at_0_5"]["roc_auc"],
        "pr_auc": result["overall_at_0_5"]["pr_auc"],
        "train_best_threshold": result["train_best_threshold"]["threshold"],
        "train_best_f1": result["train_best_threshold"]["f1"],
        "target_weighted_best_threshold": result["target_weighted_best_threshold"]["threshold"],
        "target_weighted_best_f1": result["target_weighted_best_threshold"]["f1"],
        "target_weighted_best_mcc": result["target_weighted_best_threshold"]["metrics"]["mcc"],
    }

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out-dir", default="./run8_sklearn_tree_models")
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
    drop_cols = missing_rate[missing_rate >= 0.90].index.tolist()

    print("Başlangıç feature sayısı:", X.shape[1])
    print("Drop90 silinen feature sayısı:", len(drop_cols))
    print("Drop90 silinen feature'lar:", drop_cols)

    if drop_cols:
        X = X.drop(columns=drop_cols)
        cat_cols = [c for c in cat_cols if c in X.columns]

    print("Final feature sayısı:", X.shape[1])
    print("Kategorik kolon sayısı:", len(cat_cols))

    experiments = [
        {
            "name": "v8_01_extra_trees_balanced",
            "model_type": "extra_trees",
            "n_estimators": 700,
            "max_depth": None,
            "min_samples_leaf": 2,
            "min_samples_split": 4,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "use_sample_weight": False,
            "weight_strength": 0.0,
        },
        {
            "name": "v8_02_extra_trees_target_weighted",
            "model_type": "extra_trees",
            "n_estimators": 700,
            "max_depth": None,
            "min_samples_leaf": 2,
            "min_samples_split": 4,
            "max_features": "sqrt",
            "class_weight": None,
            "use_sample_weight": True,
            "weight_strength": 0.5,
        },
        {
            "name": "v8_03_extra_trees_conservative",
            "model_type": "extra_trees",
            "n_estimators": 900,
            "max_depth": 10,
            "min_samples_leaf": 4,
            "min_samples_split": 8,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "use_sample_weight": False,
            "weight_strength": 0.0,
        },
        {
            "name": "v8_04_random_forest_balanced",
            "model_type": "random_forest",
            "n_estimators": 500,
            "max_depth": None,
            "min_samples_leaf": 2,
            "min_samples_split": 4,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
            "use_sample_weight": False,
            "weight_strength": 0.0,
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
            config=config,
            out_dir=out_dir,
            n_splits=args.n_splits,
            seed=args.seed,
        )

        summary_rows.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(
        ["target_weighted_best_f1", "target_weighted_best_mcc"],
        ascending=False,
    )

    summary.to_csv(out_dir / "summary.csv", index=False)

    print("\n========== V8 GENEL ÖZET ==========")
    print(summary.to_string(index=False))
    print(f"\nKaydedildi: {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()