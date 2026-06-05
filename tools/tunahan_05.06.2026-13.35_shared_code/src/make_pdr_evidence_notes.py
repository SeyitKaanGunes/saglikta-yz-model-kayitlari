from pathlib import Path
import json
import pandas as pd


OUT_DIR = Path("run_pdr_evidence_notes")
OUT_DIR.mkdir(exist_ok=True)

out_file = OUT_DIR / "pdr_evidence_notes.md"


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    lines = []

    lines.append("# Proje Detay Raporu Teknik Kanıt Notları\n")

    # v9 metrics
    v9 = read_json("run9_blend_v2_v3_v6_v8/blend_metrics.json")
    weighted = v9["overall_target_weighted"]
    unweighted = v9["overall_unweighted"]

    lines.append("## 1. Güncel En İyi Model: v9 Panel Bazlı Blend\n")
    lines.append(f"- Target-weighted F1: **{weighted['f1']:.4f}**")
    lines.append(f"- Target-weighted MCC: **{weighted['mcc']:.4f}**")
    lines.append(f"- Unweighted F1: **{unweighted['f1']:.4f}**")
    lines.append(f"- Unweighted MCC: **{unweighted['mcc']:.4f}**\n")

    lines.append("### v9 Panel Ağırlıkları\n")
    for panel, d in v9["panel_best"].items():
        lines.append(
            f"- **{panel}**: "
            f"v2={d['alpha_v2']:.2f}, "
            f"v3={d['alpha_v3']:.2f}, "
            f"v6={d['alpha_v6']:.2f}, "
            f"v8={d['alpha_v8']:.2f}, "
            f"threshold={d['threshold']:.3f}, "
            f"weighted F1={d['target_weighted_f1']:.4f}, "
            f"weighted MCC={d['target_weighted_mcc']:.4f}"
        )
    lines.append("")

    # lockbox
    lockbox = pd.read_csv("run10_lockbox_v9/lockbox_summary.csv")
    current = lockbox[lockbox["method"] == "current_v9"].iloc[0]

    lines.append("## 2. Lockbox Kontrolü\n")
    lines.append("- v9 threshold stratejisi tuning dışı lockbox bölümlerinde test edilmiştir.")
    lines.append(f"- Lockbox weighted F1 mean: **{current['weighted_f1_mean']:.4f}**")
    lines.append(f"- Lockbox weighted MCC mean: **{current['weighted_mcc_mean']:.4f}**")
    lines.append(f"- Lockbox unweighted F1 mean: **{current['unweighted_f1_mean']:.4f}**")
    lines.append(f"- Lockbox unweighted MCC mean: **{current['unweighted_mcc_mean']:.4f}**\n")

    # ablation
    ablation = pd.read_csv("run11_feature_family_ablation/ablation_summary.csv")
    base = ablation[ablation["experiment"] == "abl_00_all_features"].iloc[0]

    lines.append("## 3. Feature Family Ablation\n")
    lines.append(
        f"- Tüm feature'lar ile target-weighted F1: **{base['target_weighted_best_f1']:.4f}**, "
        f"MCC: **{base['target_weighted_best_mcc']:.4f}**"
    )

    for exp in ["abl_02_drop_EK", "abl_01_drop_AL", "abl_03_drop_AA", "abl_04_drop_CAT", "abl_06_drop_panel"]:
        row = ablation[ablation["experiment"] == exp].iloc[0]
        lines.append(
            f"- **{exp}**: F1={row['target_weighted_best_f1']:.4f}, "
            f"MCC={row['target_weighted_best_mcc']:.4f}, "
            f"ΔF1={row['delta_weighted_f1_vs_all']:.4f}, "
            f"ΔMCC={row['delta_weighted_mcc_vs_all']:.4f}"
        )
    lines.append("")

    # SHAP overall
    shap_v6 = pd.read_csv("run12_shap_v6/v6_shap_family_summary.csv")
    lines.append("## 4. V6 SHAP Family Summary\n")
    for _, row in shap_v6.iterrows():
        lines.append(
            f"- **{row['family']}**: "
            f"{row['total_mean_abs_shap_pct']:.2f}% toplam SHAP katkısı"
        )
    lines.append("")

    # SHAP panel pivot
    pivot = pd.read_csv("run13_shap_v6_by_panel/panel_family_shap_pivot.csv")
    lines.append("## 5. Panel Bazlı SHAP Özeti\n")
    lines.append(pivot.to_markdown(index=False))
    lines.append("")

    lines.append("## 6. Kısa Yorum\n")
    lines.append(
        "Modelin karar sinyali büyük ölçüde AL/frekans-popülasyon, EK/korunmuşluk "
        "ve AA/amino asit değişimi ailelerinden gelmektedir. Panel bilgisinin katkısı "
        "sınırlı kalmıştır. Ablation analizinde özellikle EK ailesinin çıkarılması ciddi "
        "performans kaybı yaratmıştır. Bu bulgular, modelin panel kimliğini ezberlemekten "
        "çok biyolojik olarak anlamlı anonim varyant profili özelliklerinden öğrendiğini "
        "desteklemektedir."
    )

    out_file.write_text("\n".join(lines), encoding="utf-8")

    print(f"Kaydedildi: {out_file}")


if __name__ == "__main__":
    main()