from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, matthews_corrcoef

from train_baseline_catboost import (
    PANEL_ORDER,
    TARGET_TEST_COUNTS,
    weights_for_target_prevalence,
)


INPUT = Path("run9_blend_v2_v3_v6_v8/blend_oof_predictions.csv")
OUT_DIR = Path("run18_v9_bootstrap")


def build_target_weights(df):
    y = df["Label"].astype(int).values
    weights = np.ones(len(df), dtype=float)

    for panel in PANEL_ORDER:
        idx = df["Panel"].astype(str).values == panel
        y_panel = y[idx]

        pos = TARGET_TEST_COUNTS[panel]["pos"]
        neg = TARGET_TEST_COUNTS[panel]["neg"]
        target_prev = pos / (pos + neg)

        weights[idx] = weights_for_target_prevalence(y_panel, target_prev)

    return weights


def metrics(df):
    y = df["Label"].astype(int).values
    pred = df["blend_label"].astype(int).values
    weights = build_target_weights(df)

    return {
        "weighted_f1": f1_score(y, pred, sample_weight=weights, zero_division=0),
        "weighted_precision": precision_score(y, pred, sample_weight=weights, zero_division=0),
        "weighted_recall": recall_score(y, pred, sample_weight=weights, zero_division=0),
        "weighted_mcc": matthews_corrcoef(y, pred, sample_weight=weights),
        "unweighted_f1": f1_score(y, pred, zero_division=0),
        "unweighted_precision": precision_score(y, pred, zero_division=0),
        "unweighted_recall": recall_score(y, pred, zero_division=0),
        "unweighted_mcc": matthews_corrcoef(y, pred),
    }


def summarize(values):
    arr = np.array(values, dtype=float)
    return {
        "mean": arr.mean(),
        "std": arr.std(ddof=1),
        "p025": np.percentile(arr, 2.5),
        "p50": np.percentile(arr, 50),
        "p975": np.percentile(arr, 97.5),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)

    required = ["Variant_ID", "Panel", "Label", "blend_probability", "blend_label", "threshold"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar: {missing}")

    rng = np.random.default_rng(42)
    n_boot = 1000

    rows = []

    # Overall stratified bootstrap: her panelden kendi satır sayısı kadar örnek çekiyoruz.
    panel_groups = {panel: p.copy() for panel, p in df.groupby("Panel")}

    for i in range(n_boot):
        parts = []

        for panel, p in panel_groups.items():
            sample_idx = rng.choice(p.index.to_numpy(), size=len(p), replace=True)
            parts.append(df.loc[sample_idx])

        boot = pd.concat(parts, ignore_index=True)
        m = metrics(boot)

        row = {"bootstrap_id": i, "scope": "OVERALL", "panel": "ALL"}
        row.update(m)
        rows.append(row)

        for panel, p in boot.groupby("Panel"):
            m_panel = metrics(p)
            row = {"bootstrap_id": i, "scope": "PANEL", "panel": panel}
            row.update(m_panel)
            rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "v9_bootstrap_results_long.csv", index=False)

    summary_rows = []

    for (scope, panel), g in results.groupby(["scope", "panel"]):
        for metric in [
            "weighted_f1",
            "weighted_precision",
            "weighted_recall",
            "weighted_mcc",
            "unweighted_f1",
            "unweighted_precision",
            "unweighted_recall",
            "unweighted_mcc",
        ]:
            s = summarize(g[metric].values)
            summary_rows.append({
                "scope": scope,
                "panel": panel,
                "metric": metric,
                **s,
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "v9_bootstrap_summary.csv", index=False)

    print("\n=== V9 BOOTSTRAP OVERALL SUMMARY ===")
    overall = summary[(summary["scope"] == "OVERALL") & (summary["panel"] == "ALL")]
    print(overall.to_string(index=False))

    print("\n=== V9 BOOTSTRAP PANEL WEIGHTED F1/MCC ===")
    panel_summary = summary[
        (summary["scope"] == "PANEL")
        & (summary["metric"].isin(["weighted_f1", "weighted_mcc"]))
    ].sort_values(["panel", "metric"])
    print(panel_summary.to_string(index=False))

    print("\nKaydedildi:")
    print(OUT_DIR / "v9_bootstrap_results_long.csv")
    print(OUT_DIR / "v9_bootstrap_summary.csv")


if __name__ == "__main__":
    main()