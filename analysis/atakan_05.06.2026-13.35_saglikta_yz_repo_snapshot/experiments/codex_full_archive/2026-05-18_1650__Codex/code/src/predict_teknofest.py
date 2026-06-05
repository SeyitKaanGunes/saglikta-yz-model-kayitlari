from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


ID_COL = "Variant_ID"
TARGET_COL = "Label"
PANEL_NAMES = ("MASTER", "KANSER", "PAH", "CFTR")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict pathogenicity for a Teknofest-style anonymized CSV."
    )
    parser.add_argument("input_csv", type=Path, help="Input CSV with the training schema.")
    parser.add_argument(
        "--model",
        default=Path("outputs/models/catboost_master_full.cbm"),
        type=Path,
        help="CatBoost model path for --model-mode single.",
    )
    parser.add_argument(
        "--schema",
        default=Path("outputs/preprocessing_schema.json"),
        type=Path,
        help="Preprocessing schema for --model-mode single.",
    )
    parser.add_argument(
        "--threshold-policy",
        default=Path("outputs/metrics/threshold_policy.json"),
        type=Path,
        help="Threshold policy JSON for --model-mode single.",
    )
    parser.add_argument(
        "--ensemble-manifest",
        default=Path("outputs/perfection/ensemble_manifest.json"),
        type=Path,
        help="Perfection ensemble manifest for --model-mode ensemble.",
    )
    parser.add_argument(
        "--model-mode",
        default="single",
        choices=["single", "ensemble"],
        help="Use one CatBoost model or a manifest-defined ensemble.",
    )
    parser.add_argument(
        "--panel",
        default="auto",
        choices=["auto", *PANEL_NAMES],
        help="Panel for threshold/ensemble selection. auto infers it from the filename.",
    )
    parser.add_argument(
        "--threshold-mode",
        default="global",
        choices=["global", "panel", "mcc"],
        help="Threshold policy to use for final binary predictions.",
    )
    parser.add_argument(
        "--threshold",
        default=None,
        type=float,
        help="Optional explicit decision threshold. Overrides threshold policy.",
    )
    parser.add_argument(
        "--output",
        default=Path("outputs/predictions/predictions.csv"),
        type=Path,
        help="Prediction output CSV path.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def infer_panel(input_csv: Path, panel_arg: str) -> str:
    if panel_arg != "auto":
        return panel_arg
    name = input_csv.name.upper()
    for panel in ("KANSER", "PAH", "CFTR", "MASTER"):
        if panel in name:
            return panel
    return "MASTER"


def resolve_threshold(
    policy: dict[str, Any],
    panel: str,
    threshold_mode: str,
    explicit_threshold: float | None,
) -> float:
    if explicit_threshold is not None:
        return float(explicit_threshold)
    primary = float(policy.get("primary_threshold", 0.5))
    global_threshold = float(policy.get("global_threshold", primary))
    if threshold_mode == "global":
        return global_threshold
    if threshold_mode == "mcc":
        return float(policy.get("mcc_threshold", global_threshold))
    panel_thresholds = policy.get("panel_thresholds", {})
    return float(panel_thresholds.get(panel, global_threshold))


def rank_average(scores: list[np.ndarray], weights: list[float]) -> np.ndarray:
    ranks = [pd.Series(score).rank(method="average", pct=True).to_numpy() for score in scores]
    return np.average(np.vstack(ranks), axis=0, weights=np.asarray(weights, dtype=float))


def probability_average(scores: list[np.ndarray], weights: list[float]) -> np.ndarray:
    return np.average(np.vstack(scores), axis=0, weights=np.asarray(weights, dtype=float))


def numeric_base_columns(schema: dict[str, Any]) -> list[str]:
    categorical = set(schema.get("categorical_columns", []))
    aggregate_cats = set(schema.get("aggregate_features", {}).get("categorical", []))
    categorical_base = categorical - aggregate_cats
    base = schema.get("base_feature_columns")
    if base is None:
        aggregate = set(schema.get("aggregate_features", {}).get("numeric", [])) | aggregate_cats
        base = [
            col
            for col in schema["feature_columns"]
            if col not in aggregate and not col.endswith("__missing")
        ]
    return [col for col in base if col not in categorical_base]


def add_aggregate_columns(
    raw: pd.DataFrame,
    columns: dict[str, Any],
    schema: dict[str, Any],
) -> None:
    aggregate_features = schema.get("aggregate_features", {})
    if not aggregate_features:
        return
    aggregate_numeric = set(aggregate_features.get("numeric", []))
    aggregate_cats = set(aggregate_features.get("categorical", []))
    if not aggregate_numeric and not aggregate_cats:
        return

    numeric_cols = numeric_base_columns(schema)
    categorical_cols = [
        col
        for col in schema.get("categorical_columns", [])
        if col not in aggregate_cats and col in raw.columns
    ]
    al_cols = [col for col in numeric_cols if col.startswith("AL_") and col in raw.columns]
    ek_cols = [col for col in numeric_cols if col.startswith("EK_") and col in raw.columns]
    present_numeric = [col for col in numeric_cols if col in raw.columns]
    numeric_matrix = raw[present_numeric].apply(pd.to_numeric, errors="coerce")

    def add_stats(prefix: str, cols: list[str], include_missing: bool) -> None:
        if not cols:
            columns[f"FE_{prefix}_mean"] = 0.0
            columns[f"FE_{prefix}_min"] = 0.0
            columns[f"FE_{prefix}_max"] = 0.0
            columns[f"FE_{prefix}_std"] = 0.0
            columns[f"FE_{prefix}_median"] = 0.0
            columns[f"FE_{prefix}_q25"] = 0.0
            columns[f"FE_{prefix}_q75"] = 0.0
            columns[f"FE_{prefix}_iqr"] = 0.0
            columns[f"FE_{prefix}_zero_rate"] = 0.0
            if include_missing:
                columns[f"FE_{prefix}_nonzero_count"] = 0.0
                columns[f"FE_{prefix}_missing_count"] = 0.0
                columns[f"FE_{prefix}_missing_rate"] = 0.0
            return
        matrix = raw[cols].apply(pd.to_numeric, errors="coerce")
        columns[f"FE_{prefix}_mean"] = matrix.mean(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_min"] = matrix.min(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_max"] = matrix.max(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_std"] = matrix.std(axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_median"] = matrix.median(axis=1).fillna(0.0).astype(float)
        q25 = matrix.quantile(0.25, axis=1).fillna(0.0).astype(float)
        q75 = matrix.quantile(0.75, axis=1).fillna(0.0).astype(float)
        columns[f"FE_{prefix}_q25"] = q25
        columns[f"FE_{prefix}_q75"] = q75
        columns[f"FE_{prefix}_iqr"] = (q75 - q25).astype(float)
        columns[f"FE_{prefix}_zero_rate"] = matrix.fillna(0.0).eq(0.0).mean(axis=1).astype(float)
        if include_missing:
            columns[f"FE_{prefix}_nonzero_count"] = (
                matrix.fillna(0.0).ne(0.0).sum(axis=1).astype(float)
            )
            columns[f"FE_{prefix}_missing_count"] = matrix.isna().sum(axis=1).astype(float)
            columns[f"FE_{prefix}_missing_rate"] = matrix.isna().mean(axis=1).astype(float)

    add_stats("AL", al_cols, include_missing=True)
    add_stats("EK", ek_cols, include_missing=True)
    add_stats("NUM", present_numeric, include_missing=True)
    columns["FE_row_missing_rate"] = numeric_matrix.isna().mean(axis=1).astype(float)
    columns["FE_row_zero_rate"] = numeric_matrix.fillna(0.0).eq(0.0).mean(axis=1).astype(float)
    columns["FE_row_missing_count"] = numeric_matrix.isna().sum(axis=1).astype(float)
    columns["FE_row_zero_count"] = numeric_matrix.fillna(0.0).eq(0.0).sum(axis=1).astype(float)
    columns["FE_missing_pattern_hash"] = (
        "m"
        + columns["FE_row_missing_count"].astype(int).astype(str)
        + "_z"
        + columns["FE_row_zero_count"].astype(int).astype(str)
    )

    cat_missing = pd.DataFrame(index=raw.index)
    for col in categorical_cols:
        cat_missing[col] = raw[col].isna() | (raw[col].astype("string") == "")
    columns["FE_CAT_missing_count"] = cat_missing.sum(axis=1).astype(float)
    if "AA_1" in raw.columns and "AA_2" in raw.columns:
        aa_1 = raw["AA_1"].astype("string").fillna("NA")
        aa_2 = raw["AA_2"].astype("string").fillna("NA")
        columns["FE_AA_transition_pair"] = (aa_1 + ">" + aa_2).astype(str)
    else:
        columns["FE_AA_transition_pair"] = "NA>NA"
    if "CAT_1" in raw.columns and "CAT_2" in raw.columns:
        cat_1 = raw["CAT_1"].astype("string").fillna("NA")
        cat_2 = raw["CAT_2"].astype("string").fillna("NA")
        columns["FE_CAT_pair"] = (cat_1 + "|" + cat_2).astype(str)
    else:
        columns["FE_CAT_pair"] = "NA|NA"


def add_friend_columns(raw: pd.DataFrame, columns: dict[str, Any], schema: dict[str, Any]) -> None:
    friend_features = set(schema.get("friend_features", []))
    if not friend_features:
        return

    if "AA_pair" in friend_features:
        if "AA_1" in raw.columns and "AA_2" in raw.columns:
            columns["AA_pair"] = (
                raw["AA_1"].astype("string").fillna("__MISSING__")
                + ">"
                + raw["AA_2"].astype("string").fillna("__MISSING__")
            ).astype(str)
        else:
            columns["AA_pair"] = "__MISSING__>__MISSING__"

    for a, b, new in [
        ("CAT_3", "CAT_4", "CAT_34_pair"),
        ("CAT_4", "CAT_5", "CAT_45_pair"),
        ("CAT_3", "CAT_5", "CAT_35_pair"),
    ]:
        if new not in friend_features:
            continue
        if a in raw.columns and b in raw.columns:
            columns[new] = (
                raw[a].astype("string").fillna("__MISSING__")
                + "|"
                + raw[b].astype("string").fillna("__MISSING__")
            ).astype(str)
        else:
            columns[new] = "__MISSING__|__MISSING__"

    for prefix in ["AL_", "EK_", "CAT_", "AA_"]:
        clean_prefix = prefix[:-1]
        family_cols = [col for col in raw.columns if col.startswith(prefix)]
        missing_count = f"{clean_prefix}_missing_count"
        missing_rate = f"{clean_prefix}_missing_rate"
        if missing_count in friend_features:
            columns[missing_count] = raw[family_cols].isna().sum(axis=1).astype(float) if family_cols else 0.0
        if missing_rate in friend_features:
            columns[missing_rate] = raw[family_cols].isna().mean(axis=1).astype(float) if family_cols else 0.0

        numeric_family = [
            col
            for col in family_cols
            if col in raw.columns and pd.api.types.is_numeric_dtype(raw[col])
        ]
        if not numeric_family:
            matrix = pd.DataFrame(index=raw.index)
        else:
            matrix = raw[numeric_family].apply(pd.to_numeric, errors="coerce")
        stat_values = {
            f"{clean_prefix}_num_mean": matrix.mean(axis=1).fillna(0.0).astype(float),
            f"{clean_prefix}_num_std": matrix.std(axis=1).fillna(0.0).astype(float),
            f"{clean_prefix}_num_min": matrix.min(axis=1).fillna(0.0).astype(float),
            f"{clean_prefix}_num_max": matrix.max(axis=1).fillna(0.0).astype(float),
            f"{clean_prefix}_num_nonzero_count": matrix.fillna(0.0).ne(0.0).sum(axis=1).astype(float),
        }
        for feature, values in stat_values.items():
            if feature in friend_features:
                columns[feature] = values if not matrix.empty else 0.0


def add_target_encoding_columns(columns: dict[str, Any], schema: dict[str, Any]) -> None:
    target_encoding = schema.get("target_encoding", {})
    specs = target_encoding.get("features", [])
    if not specs:
        return
    for spec in specs:
        source_col = spec["source_column"]
        output_col = spec["output_column"]
        prior = float(spec.get("prior", target_encoding.get("prior", 0.5)))
        mapping = spec.get("mapping", {})
        if source_col not in columns:
            columns[output_col] = prior
            continue
        values = pd.Series(columns[source_col]).astype("string").fillna("NA").astype(str)
        columns[output_col] = values.map(mapping).fillna(prior).astype(float)


def required_raw_columns(schema: dict[str, Any]) -> list[str]:
    base = schema.get("base_feature_columns")
    if base is not None:
        return list(base)
    aggregate_features = schema.get("aggregate_features", {})
    aggregate = set(aggregate_features.get("numeric", [])) | set(aggregate_features.get("categorical", []))
    return [
        col
        for col in schema["feature_columns"]
        if col not in aggregate and not col.endswith("__missing")
    ]


def preprocess_for_prediction(df: pd.DataFrame, schema: dict[str, Any], panel: str | None = None) -> pd.DataFrame:
    features = list(schema["feature_columns"])
    categorical = set(schema.get("categorical_columns", []))
    aggregate_cats = set(schema.get("aggregate_features", {}).get("categorical", []))
    categorical_base = categorical - aggregate_cats
    indicators = set(schema.get("numeric_missing_indicator_columns", []))
    fill_values = schema.get("numeric_fill_values", {})

    missing_raw = [
        col
        for col in required_raw_columns(schema)
        if col not in df.columns and not (col == "Panel" and panel is not None)
    ]
    if missing_raw:
        raise ValueError(f"Input is missing expected raw feature columns: {missing_raw[:10]}")

    columns: dict[str, Any] = {}
    for col in required_raw_columns(schema):
        if col == "Panel" and col not in df.columns and panel is not None:
            columns[col] = pd.Series([panel] * len(df), index=df.index).astype(str)
            continue
        if col in categorical_base:
            values = df[col].astype("string").fillna("NA")
            values = values.replace({"": "NA", "<NA>": "NA"})
            columns[col] = values.astype(str)
        else:
            values = pd.to_numeric(df[col], errors="coerce")
            fill_value = fill_values.get(col, 1.0 if col in indicators else 0.0)
            if fill_value is None:
                columns[col] = values.astype(float)
            else:
                columns[col] = values.fillna(float(fill_value)).astype(float)
            missing_col = f"{col}__missing"
            if missing_col in features:
                columns[missing_col] = values.isna().astype(float)

    add_aggregate_columns(df, columns, schema)
    add_friend_columns(df, columns, schema)
    add_target_encoding_columns(columns, schema)

    missing_features = [col for col in features if col not in columns]
    if missing_features:
        raise ValueError(f"Could not derive expected model features: {missing_features[:10]}")
    return pd.DataFrame({col: columns[col] for col in features}, index=df.index)


def predict_one_model(raw: pd.DataFrame, model_path: Path, schema_path: Path, panel: str | None = None) -> np.ndarray:
    schema = load_json(schema_path)
    features = preprocess_for_prediction(raw, schema, panel=panel)
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    return model.predict_proba(features)[:, 1]


def resolved_manifest_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def select_manifest_ensemble(manifest: dict[str, Any], panel: str) -> tuple[str, dict[str, Any]]:
    panel_ensembles = manifest.get("panel_ensembles", {})
    if panel != "MASTER" and panel in panel_ensembles and panel_ensembles[panel].get("members"):
        return f"{panel.lower()}_panel_ensemble", panel_ensembles[panel]
    return "global_ensemble", manifest["global_ensemble"]


def predict_ensemble(raw: pd.DataFrame, manifest_path: Path, panel: str) -> tuple[np.ndarray, dict[str, Any]]:
    manifest = load_json(manifest_path)
    base_dir_value = manifest.get("base_dir")
    if base_dir_value is None:
        base_dir = manifest_path.parent
    else:
        base_dir = Path(base_dir_value)
        if not base_dir.is_absolute():
            base_dir = manifest_path.parent / base_dir
    ensemble_name, ensemble = select_manifest_ensemble(manifest, panel)
    members = ensemble.get("members", [])
    if not members:
        raise ValueError(f"Selected ensemble has no members: {ensemble_name}")
    scores = []
    weights = []
    for member in members:
        model_path = resolved_manifest_path(base_dir, member["model_path"])
        schema_path = resolved_manifest_path(base_dir, member["schema_path"])
        scores.append(predict_one_model(raw, model_path, schema_path, panel=panel))
        weights.append(float(member.get("weight", 1.0)))
    mode = ensemble.get("mode", "average")
    if mode == "rank_average":
        probability = rank_average(scores, weights)
    elif mode == "average":
        probability = probability_average(scores, weights)
    else:
        raise ValueError(f"Unknown ensemble mode: {mode}")
    metadata = {
        "ensemble_name": ensemble_name,
        "ensemble_mode": mode,
        "member_count": len(members),
        "threshold_policy": manifest.get("threshold_policy", {}),
    }
    return probability, metadata


def build_output(
    raw: pd.DataFrame,
    panel: str,
    probabilities: np.ndarray,
    threshold: float,
    model_mode: str,
    metadata: dict[str, Any],
) -> pd.DataFrame:
    output = pd.DataFrame(
        {
            ID_COL: raw[ID_COL].astype(str) if ID_COL in raw.columns else raw.index.astype(str),
            "panel": panel,
            "probability_pathogenic": probabilities,
            "threshold_used": threshold,
            "prediction_threshold": threshold,
            "prediction": (probabilities >= threshold).astype(int),
            "prediction_default_0_5": (probabilities >= 0.5).astype(int),
            "model_mode": model_mode,
        }
    )
    for key, value in metadata.items():
        if key == "threshold_policy":
            continue
        output[key] = value
    if TARGET_COL in raw.columns:
        output[TARGET_COL] = pd.to_numeric(raw[TARGET_COL], errors="coerce")
    return output


def main() -> None:
    args = parse_args()
    raw = pd.read_csv(args.input_csv, low_memory=False)
    panel = infer_panel(args.input_csv, args.panel)

    if args.model_mode == "single":
        policy = load_json(args.threshold_policy) if args.threshold_policy.exists() else {}
        probabilities = predict_one_model(raw, args.model, args.schema, panel=panel)
        threshold = resolve_threshold(policy, panel, args.threshold_mode, args.threshold)
        metadata = {"model_path": str(args.model)}
    else:
        probabilities, metadata = predict_ensemble(raw, args.ensemble_manifest, panel)
        policy = metadata.get("threshold_policy", {})
        threshold = resolve_threshold(policy, panel, args.threshold_mode, args.threshold)

    output = build_output(
        raw=raw,
        panel=panel,
        probabilities=probabilities,
        threshold=threshold,
        model_mode=args.model_mode,
        metadata=metadata,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Predictions written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
