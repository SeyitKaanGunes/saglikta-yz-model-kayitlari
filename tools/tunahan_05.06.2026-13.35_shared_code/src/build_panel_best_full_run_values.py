#!/usr/bin/env python3
"""Archive panel-best full OOF predictions and metrics.

This is a record-keeping builder for the best per-panel candidates discussed on
2026-06-05.  It writes the full 3802-row OOF/router prediction file, not only the
760-row frozen holdout slice.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PANEL_ORDER = ["cftr", "kanser", "master", "pah"]
POSITIVE_PRIORS = [0.70, 0.80, 0.90]
ASSIGNMENT = Path(
    "analysis/alperen_05.06.2026-11.35_current_default_frozen_holdout_validation/"
    "holdout_assignment.csv"
)
LONG_NIGHT = Path("ensemble/Tunahan__2026-06-05_1418__friend_registry_long_night_f1_mcc_search")


def normalize_panel(value: object) -> str:
    return str(value).strip().lower()


def load_assignment(repo_root: Path) -> pd.DataFrame:
    df = pd.read_csv(repo_root / ASSIGNMENT)
    df["dataset"] = df["dataset"].map(normalize_panel)
    df["Variant_ID"] = df["Variant_ID"].astype(str)
    df["y_true"] = df["y_true"].astype(int)
    return df


def read_prob(repo_root: Path, rel_path: str, col: str) -> pd.DataFrame:
    path = repo_root / rel_path
    df = pd.read_csv(path)
    panel_col = "dataset" if "dataset" in df.columns else "panel"
    y_col = "y_true" if "y_true" in df.columns else "Label"
    out = pd.DataFrame(
        {
            "dataset": df[panel_col].map(normalize_panel),
            "fold": df["fold"] if "fold" in df.columns else pd.NA,
            "Variant_ID": df["Variant_ID"].astype(str),
            "y_true": df[y_col].astype(int),
            "probability": pd.to_numeric(df[col], errors="coerce").clip(0.0, 1.0),
        }
    )
    return out


def merge_prob(assignment: pd.DataFrame, source: pd.DataFrame, name: str) -> pd.DataFrame:
    merged = assignment.merge(
        source.rename(columns={"probability": name}),
        on=["dataset", "fold", "Variant_ID", "y_true"],
        how="left",
    )
    if name not in merged.columns:
        raise ValueError(f"Could not merge source {name}")
    if merged[name].isna().any():
        missing = int(merged[name].isna().sum())
        raise ValueError(f"Source {name} has {missing} missing rows after merge")
    return merged[["dataset", "fold", "Variant_ID", "y_true", "split", name]]


def confusion(y_true: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(pred).astype(int)
    tn = int(((y_true == 0) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    tp = int(((y_true == 1) & (pred == 1)).sum())
    return tn, fp, fn, tp


def metrics_from_counts(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    n = tn + fp + fn + tp
    actual_0 = tn + fp
    actual_1 = fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / actual_1 if actual_1 else 0.0
    specificity = tn / actual_0 if actual_0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tn + tp) / n if n else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        "n": n,
        "actual_0": actual_0,
        "actual_1": actual_1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
    }


def prior_metrics(recall: float, specificity: float, prior: float) -> dict[str, float]:
    p = prior
    n = 1.0 - p
    tp = p * recall
    fn = p * (1.0 - recall)
    tn = n * specificity
    fp = n * (1.0 - specificity)
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    k = int(prior * 100)
    return {
        f"f1_prior_{k}": f1,
        f"mcc_prior_{k}": mcc,
        f"precision_prior_{k}": precision,
        f"recall_prior_{k}": recall,
        f"specificity_prior_{k}": specificity,
        f"predicted_positive_rate_prior_{k}": tp + fp,
    }


def metric_row(df: pd.DataFrame, phase: str, scope: str) -> dict:
    tn, fp, fn, tp = confusion(df["y_true"].to_numpy(), df["prediction"].to_numpy())
    row = {"phase": phase, "scope": scope}
    row.update(metrics_from_counts(tn, fp, fn, tp))
    for prior in POSITIVE_PRIORS:
        row.update(prior_metrics(row["recall"], row["specificity"], prior))
    return row


def score(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for phase in ["dev", "holdout", "all"]:
        part = df if phase == "all" else df[df["split"] == phase]
        panel_rows = []
        for panel in PANEL_ORDER:
            panel_df = part[part["dataset"] == panel]
            row = metric_row(panel_df, phase, panel)
            panel_rows.append(row)
            rows.append(row)
        pooled = metric_row(part, phase, "pooled_all_rows")
        rows.append(pooled)
        macro = {"phase": phase, "scope": "macro_equal_panel"}
        numeric = sorted({k for row in panel_rows for k, v in row.items() if isinstance(v, (int, float, np.integer, np.floating))})
        for col in numeric:
            macro[col] = float(np.mean([row[col] for row in panel_rows]))
        for col in ["n", "actual_0", "actual_1", "tn", "fp", "fn", "tp"]:
            macro[col] = int(sum(row[col] for row in panel_rows))
        rows.append(macro)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--run-dir",
        default="ensemble/Tunahan__2026-06-05_1432__panel_best_full_run_values",
    )
    args = parser.parse_args()
    repo_root = Path(args.repo_root).resolve()
    output_dir = (repo_root / args.run_dir).resolve()
    for sub in ["metrics", "manifests", "predictions", "reports"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    assignment = load_assignment(repo_root)

    cftr = merge_prob(
        assignment,
        read_prob(repo_root, "ensemble/seyitkaangunes_28.05.2026-16.47/selected_blend_predictions.csv", "blend_y_prob"),
        "cftr_prob",
    )
    kanser = pd.read_csv(repo_root / LONG_NIGHT / "predictions/selected_candidate_all_oof_predictions.csv")
    kanser = assignment.merge(
        kanser[["dataset", "fold", "Variant_ID", "y_true", "probability"]].rename(columns={"probability": "kanser_prob"}),
        on=["dataset", "fold", "Variant_ID", "y_true"],
        how="left",
    )
    master_base = merge_prob(
        assignment,
        read_prob(repo_root, "ensemble/alperen_05.06.2026-00.58_registry_stack_fn0/selected_blend_predictions.csv", "blend_y_prob"),
        "master_base_prob",
    )
    master_partner = merge_prob(
        assignment,
        read_prob(repo_root, "analysis/alperen_04.06.2026-21.26_error_region_exploration/selected_blend_predictions.csv", "blend_y_prob"),
        "master_partner_prob",
    )
    pah = merge_prob(
        assignment,
        read_prob(repo_root, "randomforest/seyitkaangunes_28.05.2026-00.45/cv_predictions.csv", "y_prob_seed_52"),
        "pah_prob",
    )

    df = assignment.copy()
    for source in [cftr, kanser, master_base, master_partner, pah]:
        extra_cols = [c for c in source.columns if c.endswith("_prob")]
        df = df.merge(source[["dataset", "fold", "Variant_ID", "y_true", *extra_cols]], on=["dataset", "fold", "Variant_ID", "y_true"], how="left")

    thresholds = {"cftr": 0.58, "kanser": 0.26, "master": 0.335, "pah": 0.64}
    df["selected_model_owner"] = ""
    df["selected_model_id"] = ""
    df["probability"] = np.nan
    df["threshold_used"] = df["dataset"].map(thresholds).astype(float)
    df["prediction"] = np.nan

    choices = {
        "cftr": ("Seyit", "ensemble/seyitkaangunes_28.05.2026-16.47", "cftr_prob"),
        "kanser": ("Tunahan + Alperen", "alperen_00.58 + alperen_00.02 rank-blend", "kanser_prob"),
        "master": ("Tunahan guard + Alperen", "alperen_00.58 + alperen_21.26 MASTER guard", "master_base_prob"),
        "pah": ("Seyit", "randomforest/seyitkaangunes_28.05.2026-00.45 seed52", "pah_prob"),
    }
    for panel, (owner, model_id, col) in choices.items():
        mask = df["dataset"] == panel
        df.loc[mask, "selected_model_owner"] = owner
        df.loc[mask, "selected_model_id"] = model_id
        df.loc[mask, "probability"] = df.loc[mask, col]

    df["prediction"] = (df["probability"] >= df["threshold_used"]).astype(int)
    guard_mask = (
        (df["dataset"] == "master")
        & (df["prediction"] == 1)
        & df["master_base_prob"].between(0.55, 0.90)
        & (df["master_partner_prob"] < 0.45)
    )
    df.loc[guard_mask, "prediction"] = 0
    df["guard_applied"] = False
    df.loc[guard_mask, "guard_applied"] = True

    output_cols = [
        "dataset",
        "fold",
        "Variant_ID",
        "y_true",
        "split",
        "selected_model_owner",
        "selected_model_id",
        "probability",
        "threshold_used",
        "prediction",
        "guard_applied",
    ]
    df[output_cols].to_csv(output_dir / "predictions/panel_best_full_oof_predictions.csv", index=False)
    df[df["split"] == "dev"][output_cols].to_csv(output_dir / "predictions/panel_best_dev_predictions.csv", index=False)
    df[df["split"] == "holdout"][output_cols].to_csv(output_dir / "predictions/panel_best_holdout_predictions.csv", index=False)

    metrics = score(df[output_cols])
    metrics.to_csv(output_dir / "metrics/panel_best_full_run_metrics.csv", index=False)

    holdout = metrics[metrics["phase"] == "holdout"].copy()
    summary = holdout[holdout["scope"].isin(["macro_equal_panel", "pooled_all_rows", *PANEL_ORDER])][
        [
            "scope",
            "f1_prior_80",
            "mcc_prior_80",
            "precision_prior_80",
            "recall_prior_80",
            "specificity_prior_80",
            "tn",
            "fp",
            "fn",
            "tp",
        ]
    ].copy()
    summary.insert(0, "phase", "holdout")
    summary.to_csv(output_dir / "metrics/panel_best_holdout_summary.csv", index=False)

    choice_rows = []
    for panel, (owner, model_id, _) in choices.items():
        choice_rows.append(
            {
                "panel": panel,
                "owner": owner,
                "model_id": model_id,
                "threshold": thresholds[panel],
                "source_note": "full OOF prediction-level archive",
            }
        )
    pd.DataFrame(choice_rows).to_csv(output_dir / "metrics/panel_best_model_choices.csv", index=False)

    manifest = {
        "run_type": "panel_best_full_run_values",
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "row_count": int(len(df)),
        "split_counts": df["split"].value_counts().to_dict(),
        "panel_counts": df["dataset"].value_counts().to_dict(),
        "choices": choice_rows,
        "master_guard": {"lower": 0.55, "upper": 0.90, "partner_cut": 0.45, "flips_to_benign": int(guard_mask.sum())},
        "important_note": "This archive stores the discussed per-panel best values as a full 3802-row OOF/router run, not only holdout rows.",
    }
    (output_dir / "manifests/panel_best_full_run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Panel Best Full Run Values",
        "",
        "Bu klasor, konusmada listelenen panel bazli en iyi modellerin full 3802 satirlik OOF/router kaydidir.",
        "",
        "## Model Secimleri",
        "",
        "| Panel | Kimden | Model | Threshold |",
        "|---|---|---|---:|",
    ]
    for item in choice_rows:
        lines.append(f"| {item['panel'].upper()} | {item['owner']} | `{item['model_id']}` | {item['threshold']:.3f} |")
    lines += [
        "",
        "## Holdout @80 Ozeti",
        "",
        summary.to_markdown(index=False),
        "",
        "## Dosyalar",
        "",
        "- `predictions/panel_best_full_oof_predictions.csv` - 3802 satir",
        "- `predictions/panel_best_dev_predictions.csv` - 3042 satir",
        "- `predictions/panel_best_holdout_predictions.csv` - 760 satir",
        "- `metrics/panel_best_full_run_metrics.csv`",
        "- `metrics/panel_best_holdout_summary.csv`",
        "- `manifests/panel_best_full_run_manifest.json`",
        "",
    ]
    (output_dir / "reports/panel_best_full_run_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Output: {output_dir.relative_to(repo_root)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
