from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from optimize_prior_shift_thresholds import (
    ROOT,
    evaluate_thresholds,
    comparison_to_source,
    select_panel_thresholds,
    selected_predictions,
    source_selected_summary,
    summarize_selected,
)


MODEL_FAMILIES = ["catboost", "xgboost", "extratrees", "randomforest"]

SHORTLIST_RUNS = [
    "catboost/seyitkaangunes_18.05.2026-13.34",
    "catboost/seyitkaangunes_18.05.2026-14.40",
    "catboost/seyitkaangunes_18.05.2026-14.47",
    "catboost/seyitkaangunes_27.05.2026-23.14",
    "catboost/seyitkaangunes_27.05.2026-23.40",
    "catboost/seyitkaangunes_27.05.2026-23.48",
    "catboost/alperen_03.06.2026-01.00",
    "xgboost/seyitkaangunes_28.05.2026-00.35",
    "extratrees/seyitkaangunes_28.05.2026-00.40",
    "randomforest/seyitkaangunes_28.05.2026-00.45",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score existing CV prediction runs with the current F1-first, MCC-guarded prior-aware objective."
    )
    parser.add_argument("--github-login", default="alperen")
    parser.add_argument("--timestamp", default=None, help="Run timestamp in dd.MM.yyyy-HH.mm format.")
    parser.add_argument("--primary-prior", type=float, default=0.80)
    parser.add_argument("--priors", default="0.70,0.80,0.90")
    parser.add_argument("--max-expected-f1-drop", type=float, default=0.005)
    parser.add_argument("--max-observed-f1-drop", type=float, default=0.005)
    parser.add_argument("--max-recall-drop", type=float, default=0.030)
    parser.add_argument("--min-recall", type=float, default=0.90)
    parser.add_argument(
        "--all-runs",
        action="store_true",
        help="Scan every cv_predictions.csv under known model families. Default scans only the decision shortlist.",
    )
    parser.add_argument(
        "--run-folder",
        action="append",
        default=[],
        help="Additional run folder relative to repo root. Can be passed multiple times.",
    )
    return parser.parse_args()


def safe_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "", value)
    return value or "unknown"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def run_metadata(run_dir: Path, family: str) -> dict[str, Any]:
    params = load_json(run_dir / "model_params.json")
    panel_config = params.get("panel_config", {})
    panel_config_summary = ""
    if isinstance(panel_config, dict) and panel_config:
        parts = []
        for panel, cfg in sorted(panel_config.items()):
            if isinstance(cfg, dict):
                variant = cfg.get("variant") or cfg.get("single_model_run") or "configured"
                threshold = cfg.get("drop_missing_threshold")
                if threshold is not None:
                    parts.append(f"{panel}:{variant}@drop{threshold}")
                else:
                    parts.append(f"{panel}:{variant}")
        panel_config_summary = "; ".join(parts)

    variant = (
        params.get("preprocessing", {}).get("variant")
        or params.get("preprocessing_variant")
        or params.get("variant")
        or params.get("preprocess_variant")
        or params.get("experiment_type")
        or ""
    )
    return {
        "model_family": family,
        "run_folder": str(run_dir.relative_to(ROOT)),
        "variant": variant,
        "panel_config_summary": panel_config_summary,
        "validation_missing_policy": params.get("validation", {}).get("validation_missing_policy")
        or params.get("validation_missing_policy")
        or "",
        "catboost_preset": params.get("catboost_preset")
        or params.get("model_params", {}).get("catboost_preset")
        or params.get("catboost_params", {}).get("preset")
        or "",
        "seeds": ",".join(str(item) for item in params.get("seeds", [])) if isinstance(params.get("seeds"), list) else params.get("seeds", ""),
    }


def discover_prediction_runs(all_runs: bool, extra_run_folders: list[str]) -> list[tuple[str, Path]]:
    runs: list[tuple[str, Path]] = []
    if all_runs:
        for family in MODEL_FAMILIES:
            base = ROOT / family
            if not base.exists():
                continue
            for predictions_path in base.rglob("cv_predictions.csv"):
                runs.append((family, predictions_path.parent))
    else:
        for folder in [*SHORTLIST_RUNS, *extra_run_folders]:
            run_dir = ROOT / folder
            if not (run_dir / "cv_predictions.csv").exists():
                continue
            family = Path(folder).parts[0]
            runs.append((family, run_dir))

    unique: dict[str, tuple[str, Path]] = {str(run_dir.resolve()): (family, run_dir) for family, run_dir in runs}
    return sorted(unique.values(), key=lambda item: (item[0], str(item[1])))


def normalize_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"dataset", "y_true", "y_prob"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    out = df.copy()
    out["blend_y_prob"] = pd.to_numeric(out["y_prob"], errors="coerce")
    out["selected_threshold"] = 0.5
    return out.dropna(subset=["blend_y_prob"])


def score_run(
    family: str,
    run_dir: Path,
    priors: list[float],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    predictions = normalize_predictions(run_dir / "cv_predictions.csv")
    threshold_candidates = evaluate_thresholds(predictions, priors)
    selected_panel_rows = select_panel_thresholds(
        threshold_df=threshold_candidates,
        predictions=predictions,
        primary_prior=args.primary_prior,
        max_expected_f1_drop=args.max_expected_f1_drop,
        max_observed_f1_drop=args.max_observed_f1_drop,
        max_recall_drop=args.max_recall_drop,
        min_recall=args.min_recall,
    )
    selected_preds = selected_predictions(predictions, selected_panel_rows)
    selected_summary = summarize_selected(selected_preds, priors)
    source_summary = source_selected_summary(predictions, priors)
    comparison = comparison_to_source(source_summary, selected_summary)

    metadata = run_metadata(run_dir, family)
    rows: list[dict[str, Any]] = []
    for _, row in selected_summary.iterrows():
        item = {**metadata, **row.to_dict()}
        source_delta = comparison[comparison["scope"].eq(row["scope"])]
        if not source_delta.empty:
            for col in source_delta.columns:
                if col.endswith("_delta"):
                    item[col] = source_delta.iloc[0][col]
        rows.append(item)

    selected_panel = selected_panel_rows[selected_panel_rows["strategy"].eq("f1_preserving_prior_mcc_guarded")].copy()
    for key, value in metadata.items():
        selected_panel[key] = value
    return rows, selected_panel


def write_decision_note(output_dir: Path, scores: pd.DataFrame) -> None:
    macro = scores[scores["scope"].eq("macro_equal_panel")].copy()
    top_macro = macro.sort_values(
        ["f1_prior_80", "mcc", "specificity", "f1"],
        ascending=[False, False, False, False],
    ).head(12)
    top_guarded = macro.sort_values(
        ["mcc", "specificity", "f1_prior_80", "f1"],
        ascending=[False, False, False, False],
    ).head(12)

    def table(df: pd.DataFrame) -> str:
        cols = [
            "model_family",
            "run_folder",
            "variant",
            "panel_config_summary",
            "f1",
            "mcc",
            "balanced_accuracy",
            "specificity",
            "f1_prior_80",
            "mcc_prior_80",
            "fp",
            "fn",
        ]
        present = [col for col in cols if col in df.columns]
        out = df[present].copy()
        for col in out.columns:
            if pd.api.types.is_float_dtype(out[col]):
                out[col] = out[col].map(lambda value: f"{value:.6f}")
        lines = [
            "| " + " | ".join(present) + " |",
            "| " + " | ".join(["---"] * len(present)) + " |",
        ]
        for _, row in out.iterrows():
            lines.append("| " + " | ".join(str(row[col]) for col in present) + " |")
        return "\n".join(lines)

    lines = [
        f"# Prior-aware CV run screening - {output_dir.name}",
        "",
        "## Amaç",
        "",
        "Bu analiz mevcut CatBoost, XGBoost, ExtraTrees ve RandomForest OOF/CV tahminlerini aynı karar kuralıyla yeniden skorlar. Yeni model eğitimi yapılmaz; amaç preprocessing ve model aileleri arasında F1-first, MCC/specificity-guarded seçim için kanıt üretmektir.",
        "",
        "## En Yüksek Macro F1@80 Adayları",
        "",
        table(top_macro),
        "",
        "## En Güçlü MCC/Specificity Guardrail Adayları",
        "",
        table(top_guarded),
        "",
        "## Teknik Karar",
        "",
        "Mevcut en iyi genel çizgi hâlâ ensemble tarafındadır. Tekil preprocessing/model adayları, özellikle missingness ve high-missing drop varyantları, belirli panellerde destekleyici sinyal üretir; ancak ensemble operating point'i doğrudan geçmeyen tekil adaylar final varsayılan yapılmaz. Bu çıktılar yeni blend havuzuna aday seçmek ve PDR'da preprocessing kararını gerekçelendirmek için kullanılmalıdır.",
        "",
    ]
    (output_dir / "preprocessing_model_prior_screening.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    priors = [float(item.strip()) for item in args.priors.split(",") if item.strip()]
    if args.primary_prior not in priors:
        priors.append(args.primary_prior)
        priors = sorted(set(priors))

    timestamp = args.timestamp or datetime.now().strftime("%d.%m.%Y-%H.%M")
    output_dir = ROOT / "analysis" / f"{safe_slug(args.github_login)}_{timestamp}"
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    all_rows: list[dict[str, Any]] = []
    panel_rows: list[pd.DataFrame] = []
    failures: list[dict[str, str]] = []
    for family, run_dir in discover_prediction_runs(args.all_runs, args.run_folder):
        try:
            rows, panel = score_run(family, run_dir, priors, args)
            all_rows.extend(rows)
            panel_rows.append(panel)
        except Exception as exc:  # noqa: BLE001 - screening should record failed runs and continue.
            failures.append({"model_family": family, "run_folder": str(run_dir.relative_to(ROOT)), "error": str(exc)})

    scores = pd.DataFrame(all_rows)
    if scores.empty:
        raise RuntimeError("No scoreable cv_predictions.csv runs found.")

    scores.to_csv(output_dir / "prior_aware_cv_run_scores.csv", index=False)
    pd.concat(panel_rows, ignore_index=True).to_csv(output_dir / "prior_aware_panel_thresholds.csv", index=False)
    pd.DataFrame(failures).to_csv(output_dir / "screening_failures.csv", index=False)
    write_decision_note(output_dir, scores)

    params = {
        "run_type": "prior_aware_cv_run_screening",
        "families": MODEL_FAMILIES,
        "primary_prior": args.primary_prior,
        "scenario_priors": priors,
        "selection_rule": {
            "primary": "positive_class_f1",
            "guardrails": ["mcc", "specificity", "precision", "recall", "fp", "fn"],
            "max_expected_f1_drop": args.max_expected_f1_drop,
            "max_observed_f1_drop": args.max_observed_f1_drop,
            "max_recall_drop": args.max_recall_drop,
            "min_recall": args.min_recall,
        },
    }
    (output_dir / "model_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(f"Wrote prior-aware CV screening: {output_dir}")
    print(
        scores[scores["scope"].eq("macro_equal_panel")]
        .sort_values(["f1_prior_80", "mcc", "specificity"], ascending=[False, False, False])
        .head(10)[["model_family", "run_folder", "variant", "f1", "mcc", "specificity", "f1_prior_80", "mcc_prior_80"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
