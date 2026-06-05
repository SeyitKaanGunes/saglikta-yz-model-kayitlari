#!/usr/bin/env python3
"""Second-stage signature guard probe for the current panel router.

The guard only flips positive predictions to benign. MASTER is evaluated with
train-like rows for guard fitting and official-like rows as the untouched eval.
PAH is reported as OOF diagnostic because only panel-no-overlap rows are
available for the selected PAH specialist in the current prediction pool.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "router_signature_guard_probe"
DATA_DIR = ROOT / "EĞİTİM (TRAIN) SETLERİ"
PREDICTION_POOL = ROOT / "outputs" / "master_pah_mcc_beast_run" / "predictions" / "combined_validation_prediction_pool.csv"
ROUTER_BEST = (
    ROOT
    / "outputs"
    / "panel_router_score_optimizer_with_exports"
    / "metrics"
    / "deployable_panel_router_best_table.csv"
)
SIGNATURE_NUMERIC_COLS = [
    "AL_234",
    "AL_286",
    "AL_241",
    "AL_193",
    "AL_77",
    "AL_210",
    "AL_317",
    "AL_260",
    "AL_207",
    "AL_247",
    "AL_304",
    "AL_294",
    "AL_96",
    "AL_253",
    "AL_94",
    "AL_132",
    "AL_90",
    "AL_301",
    "AL_86",
    "AL_214",
    "EK_2",
    "EK_3",
    "EK_7",
]
SIGNATURE_CAT_COLS = ["CAT_1", "CAT_2", "CAT_3", "CAT_4", "CAT_5", "AA_1", "AA_2"]
PANELS = ("MASTER", "PAH")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Current router signature guard probe.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prediction-pool", type=Path, default=PREDICTION_POOL)
    parser.add_argument("--router-best", type=Path, default=ROUTER_BEST)
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "metrics": output_dir / "metrics",
        "reports": output_dir / "reports",
        "predictions": output_dir / "predictions",
        "models": output_dir / "models",
        "manifests": output_dir / "manifests",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def load_router(path: Path) -> dict[str, dict[str, Any]]:
    table = pd.read_csv(path)
    router = {}
    for panel in PANELS:
        row = table[table["dataset"].astype(str) == panel].iloc[0]
        router[panel] = {"model_id": str(row["model_id"]), "threshold": float(row["threshold"]), "candidate": str(row["candidate"])}
    return router


def load_predictions(pool: Path, router: dict[str, dict[str, Any]]) -> pd.DataFrame:
    wanted = {spec["model_id"] for spec in router.values()}
    usecols = ["model_id", "candidate", "dataset", "split_name", "seed", "Variant_ID", "label", "score"]
    chunks = []
    for chunk in pd.read_csv(pool, usecols=lambda col: col in usecols, chunksize=250_000):
        sub = chunk[chunk["model_id"].astype(str).isin(wanted)]
        if not sub.empty:
            chunks.append(sub)
    if not chunks:
        raise RuntimeError("No router prediction rows found.")
    out = pd.concat(chunks, ignore_index=True)
    out["Variant_ID"] = out["Variant_ID"].astype(str)
    out["label"] = pd.to_numeric(out["label"]).astype(int)
    out["score"] = pd.to_numeric(out["score"]).astype(float)
    return out


def read_raw(panel: str) -> pd.DataFrame:
    path = DATA_DIR / f"YARISMA_TRAIN_{panel}.csv"
    df = pd.read_csv(path)
    df["Variant_ID"] = df["Variant_ID"].astype(str)
    return df


def clean_cat(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("NA").replace({"": "NA", "<NA>": "NA", "nan": "NA"}).astype(str)


def signature_frame(panel: str, predictions: pd.DataFrame, threshold: float) -> pd.DataFrame:
    raw = read_raw(panel)
    pred = predictions[predictions["dataset"].astype(str) == panel].copy()
    pred = (
        pred.groupby(["dataset", "split_name", "Variant_ID"], as_index=False)
        .agg(label=("label", "first"), score=("score", "mean"))
        .reset_index(drop=True)
    )
    joined = pred.merge(raw, on="Variant_ID", how="left", suffixes=("", "_raw"))
    joined["base_prediction"] = (joined["score"] >= threshold).astype(int)
    joined["signed_margin"] = joined["score"] - threshold
    joined["score_margin"] = joined["signed_margin"].abs()
    feature_data: dict[str, Any] = {
        "Variant_ID": joined["Variant_ID"].astype(str),
        "label": joined["label"].astype(int),
        "score": joined["score"].astype(float),
        "split_name": joined["split_name"].astype(str),
        "base_prediction": joined["base_prediction"].astype(int),
        "signed_margin": joined["signed_margin"].astype(float),
        "score_margin": joined["score_margin"].astype(float),
    }
    sig_matrix = pd.DataFrame(index=joined.index)
    for col in [col for col in SIGNATURE_NUMERIC_COLS if col in joined.columns]:
        numeric = pd.to_numeric(joined[col], errors="coerce")
        prefix = f"SIG_{col}"
        feature_data[f"{prefix}_missing"] = numeric.isna().astype(float)
        feature_data[f"{prefix}_zero"] = numeric.fillna(0.0).eq(0.0).astype(float)
        feature_data[f"{prefix}_tiny"] = (numeric.abs().le(1e-6) & numeric.notna()).astype(float)
        feature_data[f"{prefix}_high"] = numeric.ge(0.9).fillna(False).astype(float)
        feature_data[f"{prefix}_log_abs"] = np.log1p(numeric.abs()).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        sig_matrix[col] = numeric
    feature_data["SIG_selected_missing_count"] = sig_matrix.isna().sum(axis=1).astype(float)
    feature_data["SIG_selected_zero_count"] = sig_matrix.fillna(0.0).eq(0.0).sum(axis=1).astype(float)
    feature_data["SIG_selected_tiny_count"] = sig_matrix.abs().le(1e-6).sum(axis=1).astype(float)
    feature_data["SIG_selected_high_count"] = sig_matrix.ge(0.9).sum(axis=1).astype(float)
    feature_data["SIG_selected_log_abs_mean"] = np.log1p(sig_matrix.abs()).replace([np.inf, -np.inf], np.nan).mean(axis=1).fillna(0.0)
    feature_data["SIG_selected_log_abs_max"] = np.log1p(sig_matrix.abs()).replace([np.inf, -np.inf], np.nan).max(axis=1).fillna(0.0)

    al_cols = [col for col in joined.columns if col.startswith("AL_")]
    ek_cols = [col for col in joined.columns if col.startswith("EK_")]
    al = joined[al_cols].apply(pd.to_numeric, errors="coerce")
    ek = joined[ek_cols].apply(pd.to_numeric, errors="coerce")
    al_mean = al.mean(axis=1).fillna(0.0)
    ek_mean = ek.mean(axis=1).fillna(0.0)
    feature_data["SIG_EK_AL_mean_ratio"] = (ek_mean / (al_mean.abs() + 1e-6)).replace([np.inf, -np.inf], 0.0)
    feature_data["SIG_EK_AL_missing_gap"] = ek.isna().mean(axis=1).fillna(0.0) - al.isna().mean(axis=1).fillna(0.0)
    feature_data["SIG_EK_AL_high_gap"] = ek.ge(0.9).mean(axis=1).fillna(0.0) - al.ge(0.9).mean(axis=1).fillna(0.0)

    cats = {col: clean_cat(joined[col]) if col in joined.columns else pd.Series("NA", index=joined.index) for col in SIGNATURE_CAT_COLS}
    feature_data["SIG_CAT12_key"] = cats["CAT_1"] + "|" + cats["CAT_2"]
    feature_data["SIG_CAT345_key"] = cats["CAT_3"] + "|" + cats["CAT_4"] + "|" + cats["CAT_5"]
    feature_data["SIG_AA_key"] = cats["AA_1"] + ">" + cats["AA_2"]
    feature_data["SIG_CAT_AA_key"] = feature_data["SIG_CAT12_key"].astype(str) + "||" + feature_data["SIG_AA_key"].astype(str)
    cat_missing = pd.DataFrame({col: cats[col].isin(["NA", "./."]) for col in SIGNATURE_CAT_COLS}, index=joined.index)
    feature_data["SIG_CAT_AA_missing_pattern"] = cat_missing.astype(int).astype(str).agg("".join, axis=1)
    return pd.DataFrame(feature_data)


def metric_row(panel: str, split: str, guard_name: str, y: np.ndarray, pred: np.ndarray, note: str) -> dict[str, Any]:
    y = y.astype(int)
    pred = pred.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "panel": panel,
        "split_name": split,
        "guard_name": guard_name,
        "rows": int(len(y)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "note": note,
    }


def make_guard(model_type: str) -> Pipeline:
    if model_type == "logistic":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.6, random_state=42)
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    elif model_type == "extratrees":
        clf = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=-1)
        num_pipe = SimpleImputer(strategy="median")
    else:
        raise ValueError(model_type)
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", num_pipe, []),
                        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="NA")), ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=2))]), []),
                    ],
                    remainder="drop",
                ),
            ),
            ("clf", clf),
        ]
    )


def set_columns(pipe: Pipeline, numeric_cols: list[str], cat_cols: list[str]) -> Pipeline:
    prep = pipe.named_steps["prep"]
    prep.transformers = [
        ("num", prep.transformers[0][1], numeric_cols),
        ("cat", prep.transformers[1][1], cat_cols),
    ]
    return pipe


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    excluded = {"Variant_ID", "label", "split_name", "base_prediction"}
    cat_cols = [
        col
        for col in df.columns
        if col.startswith("SIG_")
        and (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]))
        and col not in excluded
    ]
    num_cols = [col for col in df.columns if col not in excluded and col not in set(cat_cols)]
    return num_cols, cat_cols


def choose_guard_threshold(y: np.ndarray, base_pred: np.ndarray, keep_prob: np.ndarray, recall_floor: float) -> tuple[float, pd.DataFrame]:
    rows = []
    for threshold in np.round(np.arange(0.05, 0.951, 0.01), 3):
        guarded = base_pred.copy()
        guarded[(base_pred == 1) & (keep_prob < threshold)] = 0
        row = metric_row("TUNE", "guard_tune", "guard", y, guarded, "threshold_tune")
        row["guard_threshold"] = float(threshold)
        row["objective"] = 0.45 * row["mcc"] + 0.35 * row["f1"] + 0.12 * row["precision"] + 0.08 * row["specificity"]
        rows.append(row)
    grid = pd.DataFrame(rows)
    eligible = grid[grid["recall"] >= recall_floor].copy()
    if eligible.empty:
        eligible = grid.copy()
    best = eligible.sort_values(["objective", "mcc", "f1", "precision"], ascending=False).iloc[0]
    return float(best["guard_threshold"]), grid


def master_holdout_guard(df: pd.DataFrame, model_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    train = df[df["split_name"] == "balanced_like_train"].copy()
    eval_df = df[df["split_name"] == "official_like_master"].copy()
    rows = []
    grids = []
    pred_rows = []
    manifests = []
    for model_type, recall_floor in [("logistic", 0.90), ("extratrees", 0.90)]:
        pos_train = train[train["base_prediction"] == 1].copy()
        pos_eval = eval_df[eval_df["base_prediction"] == 1].copy()
        if pos_train["label"].nunique() < 2 or pos_eval.empty:
            continue
        num_cols, cat_cols = feature_columns(pos_train)
        guard = set_columns(make_guard(model_type), num_cols, cat_cols)
        y_keep = pos_train["label"].astype(int).to_numpy()
        guard.fit(pos_train[num_cols + cat_cols], y_keep)
        train_prob = guard.predict_proba(pos_train[num_cols + cat_cols])[:, 1]
        guard_threshold, grid = choose_guard_threshold(
            train["label"].to_numpy(),
            train["base_prediction"].to_numpy(),
            pd.Series(index=train.index, dtype=float).combine_first(pd.Series(train_prob, index=pos_train.index)).fillna(1.0).to_numpy(),
            recall_floor,
        )
        grid["panel"] = "MASTER"
        grid["guard_name"] = model_type
        grids.append(grid)
        eval_prob = guard.predict_proba(pos_eval[num_cols + cat_cols])[:, 1]
        model_path = model_dir / f"master_{model_type}_signature_guard.joblib"
        joblib.dump(guard, model_path)
        manifests.append(
            {
                "panel": "MASTER",
                "guard_name": f"{model_type}_guard",
                "model_path": str(model_path),
                "guard_threshold": guard_threshold,
                "numeric_columns": num_cols,
                "categorical_columns": cat_cols,
                "training_split": "MASTER balanced_like_train predicted positives",
                "eval_split": "MASTER official_like_master",
                "action": "positive_predictions_can_flip_to_0_only",
            }
        )
        guarded_eval = eval_df["base_prediction"].to_numpy(copy=True)
        prob_all_eval = pd.Series(1.0, index=eval_df.index)
        prob_all_eval.loc[pos_eval.index] = eval_prob
        guarded_eval[(eval_df["base_prediction"].to_numpy() == 1) & (prob_all_eval.to_numpy() < guard_threshold)] = 0
        base_eval = eval_df["base_prediction"].to_numpy()
        rows.append(metric_row("MASTER", "official_like_master", f"{model_type}_guard", eval_df["label"].to_numpy(), guarded_eval, f"guard_threshold={guard_threshold:.3f}"))
        rows.append(metric_row("MASTER", "official_like_master", "base_router", eval_df["label"].to_numpy(), base_eval, "baseline"))
        pred_tmp = eval_df[["Variant_ID", "label", "score", "base_prediction"]].copy()
        pred_tmp["guard_name"] = model_type
        pred_tmp["keep_probability"] = prob_all_eval.to_numpy()
        pred_tmp["guard_threshold"] = guard_threshold
        pred_tmp["guarded_prediction"] = guarded_eval
        pred_rows.append(pred_tmp)
    return (
        pd.DataFrame(rows),
        pd.concat(grids, ignore_index=True) if grids else pd.DataFrame(),
        pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame(),
        manifests,
    )


def pah_oof_guard(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    target = df[df["split_name"] == "panel_no_overlap"].copy()
    pos = target[target["base_prediction"] == 1].copy()
    rows = [metric_row("PAH", "panel_no_overlap", "base_router", target["label"].to_numpy(), target["base_prediction"].to_numpy(), "baseline")]
    pred_rows = []
    if len(pos) < 20 or pos["label"].nunique() < 2:
        return pd.DataFrame(rows), pd.DataFrame()
    num_cols, cat_cols = feature_columns(pos)
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    keep_prob = pd.Series(1.0, index=target.index, dtype=float)
    for train_idx, test_idx in splitter.split(pos, pos["label"]):
        train_pos = pos.iloc[train_idx]
        test_pos = pos.iloc[test_idx]
        guard = set_columns(make_guard("logistic"), num_cols, cat_cols)
        guard.fit(train_pos[num_cols + cat_cols], train_pos["label"].astype(int))
        keep_prob.loc[test_pos.index] = guard.predict_proba(test_pos[num_cols + cat_cols])[:, 1]
    for threshold in [0.15, 0.25, 0.35, 0.45, 0.55]:
        guarded = target["base_prediction"].to_numpy(copy=True)
        guarded[(target["base_prediction"].to_numpy() == 1) & (keep_prob.to_numpy() < threshold)] = 0
        rows.append(metric_row("PAH", "panel_no_overlap", f"logistic_oof_guard_t{threshold:.2f}", target["label"].to_numpy(), guarded, "OOF diagnostic only"))
    pred = target[["Variant_ID", "label", "score", "base_prediction"]].copy()
    pred["keep_probability"] = keep_prob.to_numpy()
    pred_rows.append(pred)
    return pd.DataFrame(rows), pd.concat(pred_rows, ignore_index=True)


def write_report(path: Path, metrics: pd.DataFrame) -> None:
    cols = ["panel", "split_name", "guard_name", "tn", "fp", "fn", "tp", "precision", "recall", "specificity", "f1", "mcc", "note"]
    display = metrics[cols].copy()
    for col in ["precision", "recall", "specificity", "f1", "mcc"]:
        display[col] = display[col].map(lambda value: f"{float(value):.4f}")
    lines = [
        "# Router Signature Guard Probe",
        "",
        "Bu kosu mevcut router modelini degistirmez; yalniz pozitif tahminleri geri cevirebilen ikinci asama guard dener.",
        "",
        "| " + " | ".join(display.columns) + " |",
        "| " + " | ".join(["---"] * len(display.columns)) + " |",
    ]
    for row in display.astype(str).values.tolist():
        lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def router_before_after(metrics: pd.DataFrame, router_best_path: Path) -> pd.DataFrame:
    current = pd.read_csv(router_best_path)
    panels = ["MASTER", "PAH", "KANSER", "CFTR"]
    base_rows = []
    for panel in panels:
        row = current[current["dataset"].astype(str) == panel].iloc[0]
        base_rows.append(
            {
                "scenario": "current_router",
                "panel": panel,
                "guard_name": "none",
                "f1": float(row["f1"]),
                "mcc": float(row["mcc"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "specificity": float(row["specificity"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
            }
        )
    guarded_master = metrics[
        (metrics["panel"] == "MASTER")
        & (metrics["guard_name"].astype(str).str.endswith("_guard"))
    ].copy()
    rows = base_rows.copy()
    for guard in guarded_master.itertuples(index=False):
        scenario = f"master_{guard.guard_name}_router"
        for base in base_rows:
            item = dict(base)
            item["scenario"] = scenario
            if item["panel"] == "MASTER":
                item.update(
                    {
                        "guard_name": guard.guard_name,
                        "f1": float(guard.f1),
                        "mcc": float(guard.mcc),
                        "precision": float(guard.precision),
                        "recall": float(guard.recall),
                        "specificity": float(guard.specificity),
                        "fp": int(guard.fp),
                        "fn": int(guard.fn),
                    }
                )
            rows.append(item)
    out = pd.DataFrame(rows)
    macro = (
        out.groupby("scenario", as_index=False)
        .agg(
            macro_f1=("f1", "mean"),
            macro_mcc=("mcc", "mean"),
            macro_precision=("precision", "mean"),
            macro_recall=("recall", "mean"),
            macro_specificity=("specificity", "mean"),
            total_fp=("fp", "sum"),
            total_fn=("fn", "sum"),
        )
    )
    return out.merge(macro, on="scenario", how="left")


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(args.output_dir)
    router = load_router(args.router_best)
    predictions = load_predictions(args.prediction_pool, router)
    panel_frames = {panel: signature_frame(panel, predictions[predictions["model_id"].astype(str) == router[panel]["model_id"]], router[panel]["threshold"]) for panel in PANELS}
    master_metrics, master_grid, master_preds, guard_manifests = master_holdout_guard(panel_frames["MASTER"], dirs["models"])
    pah_metrics, pah_preds = pah_oof_guard(panel_frames["PAH"])
    metrics = pd.concat([master_metrics, pah_metrics], ignore_index=True)
    before_after = router_before_after(metrics, args.router_best)
    metrics.to_csv(dirs["metrics"] / "guard_metrics.csv", index=False)
    before_after.to_csv(dirs["metrics"] / "guarded_router_before_after.csv", index=False)
    master_grid.to_csv(dirs["metrics"] / "master_guard_threshold_grid.csv", index=False)
    master_preds.to_csv(dirs["predictions"] / "master_guard_predictions.csv", index=False)
    pah_preds.to_csv(dirs["predictions"] / "pah_oof_guard_predictions.csv", index=False)
    (dirs["manifests"] / "master_signature_guard_manifest.json").write_text(
        json.dumps({"guards": guard_manifests, "base_router_best_table": str(args.router_best)}, indent=2),
        encoding="utf-8",
    )
    write_report(dirs["reports"] / "router_signature_guard_probe_summary.md", metrics)


if __name__ == "__main__":
    main()
