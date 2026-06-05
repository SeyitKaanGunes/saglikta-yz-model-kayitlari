from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from score_lift_experiments import (
    PANEL_NAMES,
    build_frames,
    fit_catboost,
    score_block,
)
from teknofest_report_pipeline import (
    DATASET_ORDER,
    ID_COL,
    SEED,
    TARGET_COL,
    best_f1_threshold,
    discover_input_files,
    feature_columns,
    infer_categorical_columns,
    infer_missing_indicator_columns,
    labels_at_threshold,
    read_inputs,
)


IMPROVED_PARAMS = {
    "iterations": 1000,
    "depth": 5,
    "learning_rate": 0.03,
    "l2_leaf_reg": 8,
    "random_strength": 1.5,
}
MISSING_STRATEGY = "zero_plus_missing_flags"
PRIMARY_THRESHOLD = 0.5
TUNED_THRESHOLD = 0.27
PANEL_THRESHOLDS = {
    "KANSER": 0.5,
    "PAH": 0.5,
    "CFTR": TUNED_THRESHOLD,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the selected improved CatBoost model.")
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/improved"), type=Path)
    parser.add_argument("--test-size", default=0.20, type=float)
    parser.add_argument("--threshold-step", default=0.01, type=float)
    return parser.parse_args()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in df[columns].to_dict("records"):
        cells = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = output_dir / "metrics"
    predictions_dir = output_dir / "predictions"
    models_dir = output_dir / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_frames = read_inputs(discover_input_files(args.data_root.resolve()))
    base_features = feature_columns(raw_frames)
    categorical_cols = infer_categorical_columns(raw_frames, base_features)
    numeric_cols = [col for col in base_features if col not in set(categorical_cols)]
    indicator_cols = infer_missing_indicator_columns(raw_frames, numeric_cols)
    frames, features, final_cats = build_frames(
        raw_frames,
        base_features,
        categorical_cols,
        indicator_cols,
        MISSING_STRATEGY,
    )

    master = frames["MASTER"]
    from sklearn.model_selection import train_test_split

    train_df, valid_df = train_test_split(
        master,
        test_size=args.test_size,
        random_state=SEED,
        stratify=master[TARGET_COL],
    )
    validation_model = fit_catboost(
        train_df,
        valid_df,
        features,
        final_cats,
        IMPROVED_PARAMS,
        seed=SEED,
    )
    valid_score = validation_model.predict_proba(valid_df[features])[:, 1]
    validation_threshold, _ = best_f1_threshold(
        valid_df[TARGET_COL],
        valid_score,
        args.threshold_step,
    )
    validation_rows = [
        score_block(
            "improved_regularized_depth5_zero_flags",
            "MASTER",
            "master_validation_default",
            "default_0_5",
            len(train_df),
            valid_df[TARGET_COL],
            valid_score,
            PRIMARY_THRESHOLD,
            {"model_type": "CatBoost", "missing_strategy": MISSING_STRATEGY},
        ),
        score_block(
            "improved_regularized_depth5_zero_flags",
            "MASTER",
            "master_validation_tuned",
            "validation_f1_tuned",
            len(train_df),
            valid_df[TARGET_COL],
            valid_score,
            validation_threshold,
            {"model_type": "CatBoost", "missing_strategy": MISSING_STRATEGY},
        ),
    ]
    pd.DataFrame(validation_rows).to_csv(metrics_dir / "validation_metrics.csv", index=False)

    final_model = fit_catboost(
        master,
        None,
        features,
        final_cats,
        IMPROVED_PARAMS,
        seed=SEED,
    )
    final_model.save_model(str(models_dir / "catboost_improved_master_full.cbm"))
    validation_model.save_model(str(models_dir / "catboost_improved_validation.cbm"))

    master_ids = set(master[ID_COL])
    panel_metric_rows = []
    panel_prediction_frames = []
    for panel in PANEL_NAMES:
        panel_df = frames[panel].copy()
        panel_df["master_overlap"] = panel_df[ID_COL].isin(master_ids)
        scores = final_model.predict_proba(panel_df[features])[:, 1]
        panel_predictions = pd.DataFrame(
            {
                "dataset": panel,
                ID_COL: panel_df[ID_COL].to_numpy(),
                "label": panel_df[TARGET_COL].to_numpy(),
                "probability_pathogenic": scores,
                "prediction_default_0_5": labels_at_threshold(scores, PRIMARY_THRESHOLD),
                "prediction_tuned_0_27": labels_at_threshold(scores, TUNED_THRESHOLD),
                "prediction_panel_recommended": labels_at_threshold(
                    scores, PANEL_THRESHOLDS[panel]
                ),
                "panel_recommended_threshold": PANEL_THRESHOLDS[panel],
                "master_overlap": panel_df["master_overlap"].to_numpy(),
            }
        )
        panel_prediction_frames.append(panel_predictions)

        external = panel_df[~panel_df["master_overlap"]].copy()
        external_scores = final_model.predict_proba(external[features])[:, 1]
        for mode, threshold in (
            ("default_0_5", PRIMARY_THRESHOLD),
            ("validation_f1_tuned", TUNED_THRESHOLD),
            ("panel_recommended", PANEL_THRESHOLDS[panel]),
        ):
            panel_metric_rows.append(
                score_block(
                    "improved_regularized_depth5_zero_flags",
                    panel,
                    "panel_external",
                    mode,
                    len(master),
                    external[TARGET_COL],
                    external_scores,
                    threshold,
                    {"model_type": "CatBoost", "missing_strategy": MISSING_STRATEGY},
                )
            )

    panel_predictions_df = pd.concat(panel_prediction_frames, ignore_index=True)
    panel_predictions_df.to_csv(predictions_dir / "panel_predictions_all.csv", index=False)
    panel_predictions_df[~panel_predictions_df["master_overlap"]].to_csv(
        predictions_dir / "panel_predictions_no_master_overlap.csv",
        index=False,
    )
    pd.DataFrame(panel_metric_rows).to_csv(metrics_dir / "panel_metrics.csv", index=False)

    schema = {
        "id_column": ID_COL,
        "target_column": TARGET_COL,
        "base_feature_columns": base_features,
        "feature_columns": features,
        "categorical_columns": final_cats,
        "numeric_missing_indicator_columns": indicator_cols,
        "derived_missing_flag_columns": [
            col for col in features if col.endswith("__missing")
        ],
        "missing_strategy": MISSING_STRATEGY,
        "fill_values": {
            "categorical": "NA",
            "numeric": 0.0,
            "numeric_missing_indicator": 1.0,
            "derived_missing_flag": "1.0 when source value is missing else 0.0",
        },
        "catboost_params": IMPROVED_PARAMS,
    }
    write_json(output_dir / "preprocessing_schema.json", schema)
    write_json(
        metrics_dir / "threshold_policy.json",
        {
            "primary_threshold": PRIMARY_THRESHOLD,
            "tuned_threshold": TUNED_THRESHOLD,
            "validation_best_threshold": validation_threshold,
            "panel_thresholds": PANEL_THRESHOLDS,
            "recommended_use": "0.5 for KANSER/PAH, 0.27 for CFTR or high-recall mode",
        },
    )

    summary_lines = [
        "# Improved Model Summary",
        "",
        "Selected candidate: `regularized_depth5__zero_plus_missing_flags`.",
        "",
        f"- Feature count: {len(features)}",
        f"- Derived missing flags: {len(schema['derived_missing_flag_columns'])}",
        f"- Primary threshold: {PRIMARY_THRESHOLD}",
        f"- Tuned threshold: {TUNED_THRESHOLD}",
        "",
        "## Validation Metrics",
        "",
        markdown_table(
            pd.DataFrame(validation_rows),
            ["scope", "threshold_mode", "threshold", "f1", "pr_auc", "roc_auc", "precision", "recall"],
        ),
        "",
        "## Panel External Metrics",
        "",
        markdown_table(
            pd.DataFrame(panel_metric_rows),
            ["dataset", "threshold_mode", "threshold", "f1", "pr_auc", "roc_auc", "precision", "recall"],
        ),
        "",
    ]
    (output_dir / "improved_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"Improved model: {models_dir / 'catboost_improved_master_full.cbm'}")
    print(f"Improved schema: {output_dir / 'preprocessing_schema.json'}")
    print(f"Improved summary: {output_dir / 'improved_summary.md'}")


if __name__ == "__main__":
    main()
