from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, matthews_corrcoef, confusion_matrix


BASE_DIR = Path("run11_feature_family_ablation")
OUT_FILE = BASE_DIR / "ablation_panel_summary.csv"


def metrics(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main():
    summary = pd.read_csv(BASE_DIR / "ablation_summary.csv")

    rows = []

    for _, row in summary.iterrows():
        exp = row["experiment"]
        threshold = row["target_weighted_best_threshold"]

        oof_path = BASE_DIR / exp / "oof_predictions.csv"
        if not oof_path.exists():
            print("Eksik:", oof_path)
            continue

        df = pd.read_csv(oof_path)

        for panel, p in df.groupby("Panel"):
            y = p["Label"].astype(int).values
            prob = p["pathogenic_probability"].values

            m = metrics(y, prob, threshold)

            rows.append({
                "experiment": exp,
                "dropped_families": row["dropped_families"],
                "panel": panel,
                "threshold": threshold,
                "rows": len(p),
                **m,
            })

    out = pd.DataFrame(rows)

    base = out[out["experiment"] == "abl_00_all_features"][
        ["panel", "f1", "mcc"]
    ].rename(columns={
        "f1": "base_f1",
        "mcc": "base_mcc",
    })

    out = out.merge(base, on="panel", how="left")
    out["delta_f1_vs_all"] = out["f1"] - out["base_f1"]
    out["delta_mcc_vs_all"] = out["mcc"] - out["base_mcc"]

    out = out.sort_values(["panel", "delta_f1_vs_all"])

    out.to_csv(OUT_FILE, index=False)

    print("\n=== PANEL BAZLI ABLATION ÖZETİ ===")
    print(out[[
        "panel",
        "experiment",
        "dropped_families",
        "f1",
        "mcc",
        "delta_f1_vs_all",
        "delta_mcc_vs_all",
        "fp",
        "fn",
    ]].to_string(index=False))

    print(f"\nKaydedildi: {OUT_FILE}")


if __name__ == "__main__":
    main()