from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, precision_score, recall_score, matthews_corrcoef

import umap


INPUT = Path(
    "06_Ensemble/Atakan__2026-05-25_0001__v33_team_pool_selector/"
    "metrics/v33_wide_prediction_pool.csv"
)

OUT_DIR = Path(
    "06_Ensemble/Atakan__2026-05-25_0005__v37_targeted_master_guard/metrics"
)

PANEL_ORDER = ["MASTER", "KANSER", "PAH", "CFTR"]

TARGET_PREV = {
    "MASTER": 1 / 7,
    "KANSER": 1 / 6,
    "PAH": 2 / 7,
    "CFTR": 1 / 6,
}

BASE_FEATURES_RAW = [
    "score_integrated",
    "score_proxy",
    "score_robust",
    "score_mean_3",
    "score_std_3",
    "score_min_3",
    "score_max_3",
    "score_range_3",
    "diff_proxy_integrated",
    "diff_robust_integrated",
    "diff_proxy_robust",
    "margin_integrated",
    "abs_margin_integrated",
]


def add_score_features(df):
    out = df.copy()

    score_cols = ["score_integrated", "score_proxy", "score_robust"]

    out["score_mean_3"] = out[score_cols].mean(axis=1)
    out["score_std_3"] = out[score_cols].std(axis=1)
    out["score_min_3"] = out[score_cols].min(axis=1)
    out["score_max_3"] = out[score_cols].max(axis=1)
    out["score_range_3"] = out["score_max_3"] - out["score_min_3"]

    out["diff_proxy_integrated"] = out["score_proxy"] - out["score_integrated"]
    out["diff_robust_integrated"] = out["score_robust"] - out["score_integrated"]
    out["diff_proxy_robust"] = out["score_proxy"] - out["score_robust"]

    return out


def build_target_weights(df):
    y = df["label"].astype(int).values
    panels = df["dataset"].astype(str).values
    w = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = panels == panel
        if idx.sum() == 0:
            continue

        y_p = y[idx]
        actual_prev = y_p.mean()
        target_prev = TARGET_PREV[panel]

        if actual_prev <= 0 or actual_prev >= 1:
            continue

        pos_w = target_prev / actual_prev
        neg_w = (1.0 - target_prev) / (1.0 - actual_prev)

        w[idx & (y == 1)] = pos_w
        w[idx & (y == 0)] = neg_w

    return w


def metric_dict(y, pred, sample_weight=None):
    return {
        "f1": float(f1_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "recall": float(recall_score(y, pred, sample_weight=sample_weight, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred, sample_weight=sample_weight)),
    }


def best_threshold(y, score, sample_weight=None):
    best_t = 0.5
    best_f1 = -1.0
    best_mcc = -999.0

    for t in np.linspace(0.05, 0.95, 181):
        pred = (score >= t).astype(int)
        f1 = f1_score(y, pred, sample_weight=sample_weight, zero_division=0)
        mcc = matthews_corrcoef(y, pred, sample_weight=sample_weight)

        if f1 > best_f1 or (f1 == best_f1 and mcc > best_mcc):
            best_t = float(t)
            best_f1 = float(f1)
            best_mcc = float(mcc)

    return best_t


def tune_integrated_thresholds(tune_df):
    thresholds = {}

    for split_name in sorted(tune_df["split_name"].unique()):
        split_mask = tune_df["split_name"] == split_name

        for panel in sorted(tune_df.loc[split_mask, "dataset"].unique()):
            idx = split_mask & (tune_df["dataset"] == panel)
            p = tune_df.loc[idx].copy()

            y = p["label"].astype(int).values
            score = p["score_integrated"].values
            w = build_target_weights(p)

            t = best_threshold(y, score, sample_weight=w)
            thresholds[(split_name, panel)] = t

    return thresholds


def apply_integrated_thresholds(df, thresholds):
    out = df.copy()
    out["pred_base"] = 0
    out["threshold_base"] = np.nan

    for (split_name, panel), t in thresholds.items():
        idx = (out["split_name"] == split_name) & (out["dataset"] == panel)

        if idx.sum() == 0:
            continue

        out.loc[idx, "threshold_base"] = t
        out.loc[idx, "pred_base"] = (out.loc[idx, "score_integrated"].values >= t).astype(int)

    out["margin_integrated"] = out["score_integrated"] - out["threshold_base"]
    out["abs_margin_integrated"] = out["margin_integrated"].abs()

    return out


def evaluate(df, pred_col):
    y = df["label"].astype(int).values
    pred = df[pred_col].astype(int).values
    w = build_target_weights(df)

    return metric_dict(y, pred, sample_weight=w), metric_dict(y, pred)


def evaluate_target_only(df, pred_col):
    target = df[
        (df["split_name"] == "official_like_master")
        & (df["dataset"] == "MASTER")
    ].copy()

    return evaluate(target, pred_col)


def fit_target_umap(tune_df, lock_df):
    tune_target = tune_df[
        (tune_df["split_name"] == "official_like_master")
        & (tune_df["dataset"] == "MASTER")
    ].copy()

    lock_target = lock_df[
        (lock_df["split_name"] == "official_like_master")
        & (lock_df["dataset"] == "MASTER")
    ].copy()

    scaler = StandardScaler()

    X_tune = tune_target[BASE_FEATURES_RAW].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    X_lock = lock_target[BASE_FEATURES_RAW].replace([np.inf, -np.inf], np.nan).fillna(0.0).values

    X_tune_scaled = scaler.fit_transform(X_tune)
    X_lock_scaled = scaler.transform(X_lock)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.05,
        metric="euclidean",
        random_state=42,
    )

    emb_tune = reducer.fit_transform(X_tune_scaled)
    emb_lock = reducer.transform(X_lock_scaled)

    tune_df = tune_df.copy()
    lock_df = lock_df.copy()

    tune_df["umap_1"] = 0.0
    tune_df["umap_2"] = 0.0
    lock_df["umap_1"] = 0.0
    lock_df["umap_2"] = 0.0

    tune_df.loc[tune_target.index, "umap_1"] = emb_tune[:, 0]
    tune_df.loc[tune_target.index, "umap_2"] = emb_tune[:, 1]

    lock_df.loc[lock_target.index, "umap_1"] = emb_lock[:, 0]
    lock_df.loc[lock_target.index, "umap_2"] = emb_lock[:, 1]

    return tune_df, lock_df


def train_guard_model(tune_df):
    target = tune_df[
        (tune_df["split_name"] == "official_like_master")
        & (tune_df["dataset"] == "MASTER")
        & (tune_df["pred_base"] == 1)
    ].copy()

    if len(target) < 50:
        return None, None, None

    y = target["label"].astype(int).values

    if len(np.unique(y)) < 2:
        return None, None, None

    features = BASE_FEATURES_RAW + ["umap_1", "umap_2"]

    X = target[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    w = build_target_weights(target)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    model = LogisticRegression(
        C=0.35,
        penalty="l2",
        solver="lbfgs",
        max_iter=3000,
    )

    model.fit(Xs, y, sample_weight=w)

    return model, scaler, features


def tune_guard_threshold(tune_df, model, scaler, features):
    out = tune_df.copy()
    out["pred_guarded"] = out["pred_base"].astype(int).values
    out["guard_prob"] = np.nan

    target_mask = (
        (out["split_name"] == "official_like_master")
        & (out["dataset"] == "MASTER")
        & (out["pred_base"] == 1)
    ).values

    if target_mask.sum() == 0:
        return 0.0

    X = out.loc[target_mask, features].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    Xs = scaler.transform(X)
    guard_prob = model.predict_proba(Xs)[:, 1]

    base_w, _ = evaluate_target_only(out, "pred_base")
    base_objective = base_w["f1"] + 0.20 * base_w["mcc"]

    best_t = 0.0
    best_objective = base_objective
    best_f1 = base_w["f1"]
    best_mcc = base_w["mcc"]

    for t in np.linspace(0.05, 0.95, 181):
        temp = out.copy()
        temp["pred_guarded"] = temp["pred_base"].astype(int).values

        pos_indices = temp.loc[target_mask].index
        flip_indices = pos_indices[guard_prob < t]
        temp.loc[flip_indices, "pred_guarded"] = 0

        mw, _ = evaluate_target_only(temp, "pred_guarded")

        # Official-like MASTER recall çok düşmesin.
        if mw["recall"] < base_w["recall"] * 0.94:
            continue

        # F1 düşüşüne izin verme; MCC artışı tek başına yetmesin.
        if mw["f1"] < base_w["f1"] - 0.001:
            continue

        objective = mw["f1"] + 0.20 * mw["mcc"]

        if objective > best_objective:
            best_t = float(t)
            best_objective = objective
            best_f1 = mw["f1"]
            best_mcc = mw["mcc"]

    return best_t


def apply_guard(lock_df, model, scaler, features, threshold):
    out = lock_df.copy()
    out["pred_guarded"] = out["pred_base"].astype(int).values
    out["guard_prob"] = np.nan

    if model is None or threshold <= 0:
        return out

    target_mask = (
        (out["split_name"] == "official_like_master")
        & (out["dataset"] == "MASTER")
        & (out["pred_base"] == 1)
    ).values

    if target_mask.sum() == 0:
        return out

    X = out.loc[target_mask, features].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    Xs = scaler.transform(X)

    guard_prob = model.predict_proba(Xs)[:, 1]

    pos_indices = out.loc[target_mask].index
    out.loc[pos_indices, "guard_prob"] = guard_prob

    flip_indices = pos_indices[guard_prob < threshold]
    out.loc[flip_indices, "pred_guarded"] = 0

    return out


def lockbox_test(df):
    groups = df["Variant_ID"].astype(str).values
    strat_y = (
        df["split_name"].astype(str)
        + "_"
        + df["dataset"].astype(str)
        + "_"
        + df["label"].astype(str)
    )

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
            tune = df.iloc[tune_idx].copy()
            lock = df.iloc[lock_idx].copy()

            thresholds = tune_integrated_thresholds(tune)

            tune = apply_integrated_thresholds(tune, thresholds)
            lock = apply_integrated_thresholds(lock, thresholds)

            tune = add_score_features(tune)
            lock = add_score_features(lock)

            tune, lock = fit_target_umap(tune, lock)

            base_all_w, base_all_u = evaluate(lock, "pred_base")
            base_target_w, base_target_u = evaluate_target_only(lock, "pred_base")

            model, scaler, features = train_guard_model(tune)

            if model is None:
                guard_threshold = 0.0
                guarded = lock.copy()
                guarded["pred_guarded"] = guarded["pred_base"]
            else:
                guard_threshold = tune_guard_threshold(tune, model, scaler, features)
                guarded = apply_guard(lock, model, scaler, features, guard_threshold)

            guard_all_w, guard_all_u = evaluate(guarded, "pred_guarded")
            guard_target_w, guard_target_u = evaluate_target_only(guarded, "pred_guarded")

            for scope, method, mw, mu in [
                ("ALL", "integrated_baseline", base_all_w, base_all_u),
                ("ALL", "v37_targeted_master_guard", guard_all_w, guard_all_u),
                ("OFFICIAL_MASTER", "integrated_baseline", base_target_w, base_target_u),
                ("OFFICIAL_MASTER", "v37_targeted_master_guard", guard_target_w, guard_target_u),
            ]:
                rows.append({
                    "seed": seed,
                    "fold": fold,
                    "scope": scope,
                    "method": method,
                    "weighted_f1": mw["f1"],
                    "weighted_mcc": mw["mcc"],
                    "weighted_precision": mw["precision"],
                    "weighted_recall": mw["recall"],
                    "unweighted_f1": mu["f1"],
                    "unweighted_mcc": mu["mcc"],
                })

            cfg_rows.append({
                "seed": seed,
                "fold": fold,
                "guard_threshold": guard_threshold,
                "official_base_f1": base_target_w["f1"],
                "official_guard_f1": guard_target_w["f1"],
                "official_base_mcc": base_target_w["mcc"],
                "official_guard_mcc": guard_target_w["mcc"],
                "official_base_precision": base_target_w["precision"],
                "official_guard_precision": guard_target_w["precision"],
                "official_base_recall": base_target_w["recall"],
                "official_guard_recall": guard_target_w["recall"],
                "base_positive_count": int((lock["pred_base"] == 1).sum()),
                "guard_positive_count": int((guarded["pred_guarded"] == 1).sum()),
                "flipped_count": int(((lock["pred_base"] == 1) & (guarded["pred_guarded"] == 0)).sum()),
            })

    long = pd.DataFrame(rows)
    cfg = pd.DataFrame(cfg_rows)

    summary = (
        long.groupby(["scope", "method"])
        .agg(
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
            weighted_mcc_mean=("weighted_mcc", "mean"),
            weighted_mcc_std=("weighted_mcc", "std"),
            weighted_precision_mean=("weighted_precision", "mean"),
            weighted_recall_mean=("weighted_recall", "mean"),
            unweighted_f1_mean=("unweighted_f1", "mean"),
            unweighted_mcc_mean=("unweighted_mcc", "mean"),
        )
        .reset_index()
        .sort_values(["scope", "weighted_f1_mean"], ascending=[True, False])
    )

    return long, cfg, summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)
    df = add_score_features(df)

    print("Input:", INPUT)
    print("Shape:", df.shape)

    long, cfg, summary = lockbox_test(df)

    long.to_csv(OUT_DIR / "v37_lockbox_long.csv", index=False)
    cfg.to_csv(OUT_DIR / "v37_lockbox_configs.csv", index=False)
    summary.to_csv(OUT_DIR / "v37_lockbox_summary.csv", index=False)

    print("\n=== V37 LOCKBOX SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== V37 CONFIG SUMMARY ===")
    print(cfg.describe().to_string())

    print("\n=== V37 CONFIG HEAD ===")
    print(cfg.head(20).to_string(index=False))

    print("\nSaved:", OUT_DIR)


if __name__ == "__main__":
    main()