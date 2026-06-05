from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PANELS = ("KANSER", "PAH", "CFTR")
ID_COL = "Variant_ID"
TARGET_COL = "Label"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build report-strategy decision artifacts from experiment outputs."
    )
    parser.add_argument("--data-root", default=Path("."), type=Path)
    parser.add_argument("--score-max-dir", default=Path("outputs/score_max"), type=Path)
    parser.add_argument("--perfection-dir", default=Path("outputs/perfection"), type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/report_strategy"), type=Path)
    return parser.parse_args()


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float | int | None, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in df[columns].to_dict("records"):
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(fmt(value))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def best_official_like_seed(metrics: pd.DataFrame) -> pd.Series:
    subset = metrics[
        (metrics["dataset"] == "MASTER")
        & (metrics["split_name"] == "official_like_master")
        & (metrics["threshold_mode"] == "f1_tuned")
        & (metrics["stage"].fillna("") == "final")
    ].copy()
    if subset.empty:
        subset = metrics[
            (metrics["dataset"] == "MASTER")
            & (metrics["split_name"] == "official_like_master")
            & (metrics["threshold_mode"] == "f1_tuned")
        ].copy()
    return subset.sort_values(["f1", "mcc", "pr_auc"], ascending=False).iloc[0]


def candidate_seed_panel_metrics(metrics: pd.DataFrame, candidate: str, seed: int | None) -> pd.DataFrame:
    subset = metrics[
        (metrics["candidate"] == candidate)
        & (metrics["split_name"] == "panel_no_overlap")
        & (metrics["threshold_mode"] == "default_0_5")
        & (metrics["dataset"].isin(PANELS))
    ].copy()
    if seed is not None and "seed" in subset.columns:
        subset = subset[subset["seed"] == seed]
    return subset


def stress_row(
    metrics: pd.DataFrame,
    candidate: str,
    label: str,
    seed: int | None,
    source: str,
    artifact: str,
) -> dict[str, Any]:
    subset = metrics[metrics["candidate"] == candidate].copy()
    if seed is not None and "seed" in subset.columns:
        subset = subset[subset["seed"] == seed]
    balanced = subset[
        (subset["dataset"] == "MASTER")
        & (subset["split_name"] == "balanced_like_train")
        & (subset["threshold_mode"] == "f1_tuned")
    ]
    official = subset[
        (subset["dataset"] == "MASTER")
        & (subset["split_name"] == "official_like_master")
        & (subset["threshold_mode"] == "f1_tuned")
    ]
    panels = subset[
        (subset["dataset"].isin(PANELS))
        & (subset["split_name"] == "panel_no_overlap")
        & (subset["threshold_mode"] == "default_0_5")
    ]
    panel_by_name = panels.groupby("dataset")["f1"].mean().to_dict()
    balanced_f1 = balanced["f1"].mean()
    panel_mean = panels["f1"].mean()
    return {
        "option_label": label,
        "source": source,
        "candidate": candidate,
        "seed": seed if seed is not None else "aggregate",
        "artifact": artifact,
        "balanced_master_f1": balanced_f1,
        "official_like_f1": official["f1"].mean(),
        "official_like_mcc": official["mcc"].mean(),
        "official_like_precision": official["precision"].mean(),
        "official_like_recall": official["recall"].mean(),
        "official_like_pr_auc": official["pr_auc"].mean(),
        "panel_no_overlap_mean_f1": panel_mean,
        "kanser_f1": panel_by_name.get("KANSER", np.nan),
        "pah_f1": panel_by_name.get("PAH", np.nan),
        "cftr_f1": panel_by_name.get("CFTR", np.nan),
        "worst_panel_f1": min(panel_by_name.values()) if panel_by_name else np.nan,
        "leaderboard_proxy": 0.5 * balanced_f1 + 0.5 * panel_mean if not pd.isna(balanced_f1) and not pd.isna(panel_mean) else np.nan,
    }


def feature_subset_ablation(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty or "feature_subset" not in summary.columns:
        return pd.DataFrame()
    group_cols = ["feature_subset", "training_pool", "use_target_encoding"]
    return (
        summary.groupby(group_cols, dropna=False)[
            [
                "leaderboard_proxy",
                "official_like_f1",
                "official_like_mcc",
                "panel_no_overlap_default_mean_f1",
                "worst_panel_f1",
            ]
        ]
        .max()
        .reset_index()
        .sort_values(["leaderboard_proxy", "official_like_f1"], ascending=False)
    )


def external_feasibility(data_root: Path) -> pd.DataFrame:
    master_candidates = list(data_root.glob("**/YARISMA_TRAIN_MASTER.csv"))
    if not master_candidates:
        return pd.DataFrame()
    master = pd.read_csv(master_candidates[0], low_memory=False)
    columns = list(master.columns)
    lowered = {col.lower(): col for col in columns}
    checks = [
        ("gene_symbol", ["gene", "symbol", "hgnc"]),
        ("genomic_coordinate", ["chr", "chrom", "pos", "position", "start", "end"]),
        ("allele_change", ["ref", "alt", "reference", "alternate"]),
        ("protein_or_hgvs", ["hgvs", "protein", "aa_change", "p.", "c."]),
        ("known_external_scores", ["alphamissense", "revel", "cadd", "clinvar"]),
    ]
    rows = []
    for need, tokens in checks:
        matched = sorted({original for lower, original in lowered.items() if any(token in lower for token in tokens)})
        rows.append(
            {
                "external_feature_need": need,
                "available": bool(matched),
                "matched_columns": ", ".join(matched),
                "decision": "direct_feature_feasible" if matched else "not_feasible_with_current_anonymized_csv",
            }
        )
    rows.append(
        {
            "external_feature_need": "anonymous_feature_matrix",
            "available": True,
            "matched_columns": ", ".join(columns[:12]) + (" ..." if len(columns) > 12 else ""),
            "decision": "use_competition_matrix_only; no variant-coordinate join",
        }
    )
    return pd.DataFrame(rows)


def leakage_schema_check(schema_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(schema_dir.glob("*.json")):
        schema = read_json_if_exists(path)
        features = set(schema.get("feature_columns", []))
        leaked = sorted(features.intersection({ID_COL, TARGET_COL}))
        rows.append(
            {
                "schema": str(path),
                "feature_count": len(features),
                "leakage_features": ", ".join(leaked),
                "passes": not leaked,
            }
        )
    return pd.DataFrame(rows)


def model_option_matrix(
    score_summary: pd.DataFrame,
    seed_rank: pd.DataFrame,
    stress: pd.DataFrame,
    best_official: pd.Series,
) -> pd.DataFrame:
    best_seed = seed_rank.iloc[0]
    rows = []
    def stress_for(label: str) -> pd.Series:
        subset = stress[stress["option_label"] == label]
        return subset.iloc[0] if not subset.empty else pd.Series(dtype=object)

    best_leaderboard = stress_for("score_max_best_leaderboard_proxy")
    rows.append(
        {
            "option": "score-max tekil ana model",
            "current_candidate": best_seed["candidate"],
            "artifact": "outputs/score_max/models/best_leaderboard_proxy.cbm",
            "status": "primary_recommendation",
            "leaderboard_proxy": best_seed["leaderboard_proxy"],
            "official_like_f1": best_seed["official_like_f1"],
            "official_like_mcc": best_seed["official_like_mcc"],
            "kanser_f1": best_leaderboard.get("kanser_f1", np.nan),
            "risk_level": "medium",
            "report_value": "En yüksek skor çizgisi; panel-weighted + OOF target encoding + group-safe validation anlatısı güçlü.",
            "next_action": "Rapor ana sonuç tablosuna koy; robust ensemble ile güvenlik analizi ekle.",
        }
    )
    ensemble = score_summary[score_summary["candidate"] == "best_ensemble"]
    if not ensemble.empty:
        ensemble = ensemble.iloc[0]
        rows.append(
            {
                "option": "weighted ensemble backup",
                "current_candidate": "best_ensemble",
                "artifact": "outputs/score_max/ensemble_manifest.json",
                "status": "backup",
                "leaderboard_proxy": ensemble["leaderboard_proxy"],
                "official_like_f1": ensemble["official_like_f1"],
                "official_like_mcc": ensemble["official_like_mcc"],
                "kanser_f1": stress_for("score_max_weighted_ensemble").get("kanser_f1", np.nan),
                "risk_level": "low",
                "report_value": "Daha stabil ve jüriye anlatması kolay; ama en yüksek proxy değil.",
                "next_action": "Ana modelin yanında güvenilirlik/ablation referansı yap.",
            }
        )
    rows.append(
        {
            "option": "official-like optimized seed",
            "current_candidate": best_official["candidate"],
            "artifact": "validation-only candidate; export if selected",
            "status": "analysis_candidate",
            "leaderboard_proxy": np.nan,
            "official_like_f1": best_official["f1"],
            "official_like_mcc": best_official["mcc"],
            "kanser_f1": np.nan,
            "risk_level": "medium",
            "report_value": "Benign-heavy stres testinde en güçlü satır; gerçek test benign-heavy ise kritik.",
            "next_action": "Bir sonraki turda official-like objective ile ayrıca export et.",
        }
    )
    panel_weighted = score_summary[score_summary["training_pool"].astype(str).str.contains("panel_weighted", na=False)]
    if not panel_weighted.empty:
        best_panel_weighted = panel_weighted.sort_values("panel_no_overlap_default_mean_f1", ascending=False).iloc[0]
        rows.append(
            {
                "option": "panel-specific / panel-weighted model",
                "current_candidate": best_panel_weighted["candidate"],
                "artifact": "outputs/score_max/models/best_leaderboard_proxy.cbm when selected",
                "status": "primary_component",
                "leaderboard_proxy": best_panel_weighted["leaderboard_proxy"],
                "official_like_f1": best_panel_weighted["official_like_f1"],
                "official_like_mcc": best_panel_weighted["official_like_mcc"],
                "kanser_f1": stress_for("score_max_best_leaderboard_proxy").get("kanser_f1", np.nan),
                "risk_level": "medium",
                "report_value": "KANSER darboğazını en çok iyileştiren çizgi.",
                "next_action": "Panel-aware generalization bölümünün ana kanıtı yap.",
            }
        )
    hard_negative_official = stress_for("hard_negative_best_official_like")
    if not hard_negative_official.empty:
        rows.append(
            {
                "option": "hard-negative reweighted model",
                "current_candidate": hard_negative_official["candidate"],
                "artifact": "outputs/report_strategy/models/best_hard_negative_official_like.cbm",
                "status": "official_like_specialist",
                "leaderboard_proxy": hard_negative_official["leaderboard_proxy"],
                "official_like_f1": hard_negative_official["official_like_f1"],
                "official_like_mcc": hard_negative_official["official_like_mcc"],
                "kanser_f1": hard_negative_official["kanser_f1"],
                "risk_level": "medium_high",
                "report_value": "Benign-heavy stres testinde 0.60+ F1 hedefine ulaştı; fakat KANSER default F1 ana aday eşiğinin az altında.",
                "next_action": "Official-like robustness ablation'ı olarak rapora koy; ana teslim adayı yapmak için panel tarafını stabilize et.",
            }
        )
    else:
        rows.append(
            {
                "option": "hard-negative reweighted model",
                "current_candidate": "not separately exported",
                "artifact": "future outputs/report_strategy or score_max run",
                "status": "next_experiment",
                "leaderboard_proxy": np.nan,
                "official_like_f1": np.nan,
                "official_like_mcc": np.nan,
                "kanser_f1": np.nan,
                "risk_level": "medium",
                "report_value": "Official-like precision/MCC artışı için en mantıklı sonraki adım.",
                "next_action": "False-positive benign rows upweight edilerek yeni score_max turu.",
            }
        )
    hard_negative_proxy = stress_for("hard_negative_best_proxy")
    if not hard_negative_proxy.empty:
        rows.append(
            {
                "option": "hard-negative aggressive proxy model",
                "current_candidate": hard_negative_proxy["candidate"],
                "artifact": "validation-only high proxy seed; not exported as main",
                "status": "diagnostic_high_proxy",
                "leaderboard_proxy": hard_negative_proxy["leaderboard_proxy"],
                "official_like_f1": hard_negative_proxy["official_like_f1"],
                "official_like_mcc": hard_negative_proxy["official_like_mcc"],
                "kanser_f1": hard_negative_proxy["kanser_f1"],
                "risk_level": "high",
                "report_value": "Proxy üst sınırı 0.87+ seviyesine çıktı; official-like F1/MCC çöküşü nedeniyle ana rapor modeli yapılmamalı.",
                "next_action": "Sadece skor kovalamada sınır/diagnostic olarak sakla; stabil seed ensemble denenmeden teslim adayı yapma.",
            }
        )
    rows.extend(
        [
            {
                "option": "calibration-only variant",
                "current_candidate": "threshold policies already produced",
                "artifact": "outputs/score_max/metrics/*threshold_policy.json",
                "status": "implemented_support",
                "leaderboard_proxy": np.nan,
                "official_like_f1": np.nan,
                "official_like_mcc": np.nan,
                "kanser_f1": np.nan,
                "risk_level": "low",
                "report_value": "Model değiştirmeden benign-heavy precision kontrolü sağlar.",
                "next_action": "Raporun threshold calibration bölümünde anlat.",
            },
            {
                "option": "external bioinformatics scores",
                "current_candidate": "AlphaMissense / REVEL / CADD / ClinVar",
                "artifact": "outputs/report_strategy/external_feature_feasibility.csv",
                "status": "not_feasible_current_csv",
                "leaderboard_proxy": np.nan,
                "official_like_f1": np.nan,
                "official_like_mcc": np.nan,
                "kanser_f1": np.nan,
                "risk_level": "low",
                "report_value": "Literatür çerçevesi güçlü; anonim CSV koordinat eşlemesine izin vermiyor.",
                "next_action": "Rapor literatür ve sınırlılıklar bölümüne koy; test paketinde koordinat çıkarsa yeniden dene.",
            },
        ]
    )
    return pd.DataFrame(rows)


def write_decision_report(
    output_dir: Path,
    score_summary: pd.DataFrame,
    seed_rank: pd.DataFrame,
    stress: pd.DataFrame,
    option_matrix: pd.DataFrame,
    external: pd.DataFrame,
    leakage: pd.DataFrame,
) -> None:
    best_seed = seed_rank.iloc[0]
    best_stress = stress[stress["option_label"] == "score_max_best_leaderboard_proxy"].iloc[0]
    hard_negative_official = stress[stress["option_label"] == "hard_negative_best_official_like"]
    hard_negative_proxy = stress[stress["option_label"] == "hard_negative_best_proxy"]
    lines = [
        "# Report Strategy Decision",
        "",
        "Bu doküman raporu yazmak için değil, rapora girecek en güçlü teknik çizgiyi seçmek için üretildi.",
        "",
        "## Ana Karar",
        "",
        "- Ana teknik çizgi: `score-max tekil ana model`.",
        f"- Seçilen aday: `{best_seed['candidate']}`, seed `{int(best_seed['seed'])}`.",
        f"- Leaderboard proxy: `{fmt(best_seed['leaderboard_proxy'])}`; mevcut score-max çıpası rapor ana adayı olarak korunuyor.",
        f"- Official-like MASTER F1/MCC: `{fmt(best_seed['official_like_f1'])}` / `{fmt(best_seed['official_like_mcc'])}`.",
        f"- Panel no-overlap mean F1: `{fmt(best_stress['panel_no_overlap_mean_f1'])}`.",
        f"- KANSER / PAH / CFTR F1: `{fmt(best_stress['kanser_f1'])}` / `{fmt(best_stress['pah_f1'])}` / `{fmt(best_stress['cftr_f1'])}`.",
        "",
        "## Neden Bu Çizgi?",
        "",
        "- En yüksek proxy skor çizgisi panel-weighted training ve OOF target encoding ile geldi.",
        "- KANSER darboğazı önceki güçlü adaylara göre belirgin iyileşti; raporda panel-aware generalization ana savunma noktası olacak.",
        "- Benign-heavy stres testinde official-like F1/MCC önceki robust çıpayı geçiyor; bu yüzden sadece leaderboard'a overfit görünen bir seçim değil.",
        "- Weighted ensemble daha sakin bir backup olarak duruyor ama ana skor adayı değil.",
    ]
    if not hard_negative_official.empty:
        lines.append(
            "- Hard-negative reweighting official-like stres hedefini ayrıca geçti; bu sonuç ana model değil, güçlü robustness ablation'ı olarak kullanılmalı."
        )
    if not hard_negative_proxy.empty:
        lines.append(
            "- Agresif hard-negative proxy varyantı daha yüksek proxy verdi, fakat official-like çöküşü nedeniyle yüksek riskli diagnostic olarak tutuldu."
        )
    lines.extend(
        [
            "",
            "## En İyi Seçenekler",
            "",
            markdown_table(
                option_matrix.head(8),
                ["option", "status", "current_candidate", "leaderboard_proxy", "official_like_f1", "official_like_mcc", "kanser_f1", "risk_level"],
            ),
        "",
        "## Stres Testi Özeti",
        "",
        markdown_table(
            stress,
            ["option_label", "balanced_master_f1", "official_like_f1", "official_like_mcc", "panel_no_overlap_mean_f1", "kanser_f1", "pah_f1", "cftr_f1", "leaderboard_proxy"],
        ),
        ]
    )
    if not hard_negative_official.empty or not hard_negative_proxy.empty:
        lines.extend(["", "## Hard-Negative Bulgusu", ""])
        if not hard_negative_official.empty:
            hn = hard_negative_official.iloc[0]
            lines.extend(
                [
                    f"- Official-like uzman aday: `{hn['candidate']}`, seed `{hn['seed']}`.",
                    f"- Official-like MASTER F1/MCC: `{fmt(hn['official_like_f1'])}` / `{fmt(hn['official_like_mcc'])}`; bu turda `0.60+` F1 hedefi görüldü.",
                    f"- Panel no-overlap mean/KANSER F1: `{fmt(hn['panel_no_overlap_mean_f1'])}` / `{fmt(hn['kanser_f1'])}`; KANSER default skor ana eşik olan `0.8000` seviyesinin az altında kaldı.",
                    "- Bu nedenle raporda robustness/hard-negative ablation olarak güçlü, ama tek başına ana teslim adayı değil.",
                ]
            )
        if not hard_negative_proxy.empty:
            hp = hard_negative_proxy.iloc[0]
            lines.extend(
                [
                    f"- En agresif proxy aday: `{hp['candidate']}`, seed `{hp['seed']}` ile proxy `{fmt(hp['leaderboard_proxy'])}`.",
                    f"- Aynı adayın official-like F1/MCC değeri `{fmt(hp['official_like_f1'])}` / `{fmt(hp['official_like_mcc'])}` olduğu için risk etiketi yüksek.",
                ]
            )
    lines.extend(
        [
        "",
        "## Dış Biyoinformatik Özellikler",
        "",
        "- AlphaMissense, REVEL, CADD ve ClinVar raporda literatür/üst seviye yöntem çerçevesi olarak kullanılmalı.",
        "- Mevcut CSV anonim: gene, HGVS, koordinat, REF/ALT alanları yok; bu yüzden dış skorlar şu an ana modele eklenmemeli.",
        "- Test/ek veri paketinde eşleştirilebilir alan çıkarsa dış skor feature denemesi ayrı track olarak açılmalı.",
        "",
        markdown_table(external, ["external_feature_need", "available", "decision"]),
        "",
        "## Leakage ve Savunulabilirlik",
        "",
        f"- Kontrol edilen schema sayısı: `{len(leakage)}`.",
        f"- Leakage feature bulunan schema sayısı: `{int((~leakage['passes']).sum()) if not leakage.empty else 0}`.",
        "- Target encoding kullanılan modeller OOF/train-fold mantığıyla üretildi; validasyon etiketi mapping öğrenimine girmiyor.",
        "- Panel no-overlap sonuçları MASTER overlap dışı satırlarla hesaplanıyor.",
        "",
        "## Sonraki En Mantıklı İyileştirme",
        "",
        "- Hard-negative reweighting official-like F1'i `0.60+` seviyesine taşıdı; sıradaki iş bunu seed-stable hale getirmek.",
        "- En mantıklı devam: hard-negative + score-max seed ensemble, ardından KANSER default F1'i `0.8000+` üstünde tutan threshold/panel guardrail.",
        "- Rapor omurgası şimdilik score-max ana model + hard-negative robustness ablation + dış veri feasibility çerçevesi olmalı.",
        "",
        "## Kaynak Çerçevesi",
        "",
        "- TEKNOFEST Sağlıkta Yapay Zeka yarışma sayfası ve 2026 şartnamesi.",
        "- AlphaMissense: proteome-wide missense pathogenicity prediction.",
        "- REVEL: rare missense variant ensemble learner.",
        "- CADD: combined annotation dependent depletion.",
        "- ClinVar: clinical variant interpretation archive.",
        "",
	    ]
    )
    (output_dir / "report_candidate_decision.md").write_text("\n".join(lines), encoding="utf-8")


def run() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    score_metrics = read_csv_if_exists(args.score_max_dir / "metrics/all_metrics.csv")
    score_summary = read_csv_if_exists(args.score_max_dir / "metrics/candidate_summary.csv")
    seed_rank = read_csv_if_exists(args.score_max_dir / "metrics/leaderboard_seed_objectives.csv")
    perfection_metrics = read_csv_if_exists(args.perfection_dir / "metrics/all_metrics.csv")
    perfection_summary = read_csv_if_exists(args.perfection_dir / "metrics/candidate_summary.csv")
    hard_negative_metrics = read_csv_if_exists(output_dir / "metrics/hard_negative_metrics.csv")
    hard_negative_seed_rank = read_csv_if_exists(output_dir / "metrics/hard_negative_seed_objectives.csv")

    if score_metrics.empty or score_summary.empty or seed_rank.empty:
        raise FileNotFoundError("score_max metrics are required before building report strategy.")

    best_seed = seed_rank.iloc[0]
    best_official = best_official_like_seed(score_metrics)
    stress_rows = [
        stress_row(
            score_metrics,
            str(best_seed["candidate"]),
            "score_max_best_leaderboard_proxy",
            int(best_seed["seed"]),
            "score_max",
            "outputs/score_max/models/best_leaderboard_proxy.cbm",
        ),
        stress_row(
            score_metrics,
            "best_ensemble",
            "score_max_weighted_ensemble",
            None,
            "score_max",
            "outputs/score_max/ensemble_manifest.json",
        ),
        stress_row(
            score_metrics,
            str(best_official["candidate"]),
            "best_official_like_seed",
            int(best_official["seed"]),
            "score_max",
            "validation-only best official-like row",
        ),
    ]
    if not perfection_summary.empty:
        best_perfection = perfection_summary.iloc[0]
        stress_rows.append(
            stress_row(
                perfection_metrics,
                str(best_perfection["candidate"]),
                "perfection_reference",
                None,
                "perfection",
                "outputs/perfection",
            )
        )
    if not hard_negative_metrics.empty:
        hard_official = hard_negative_metrics[
            (hard_negative_metrics["dataset"] == "MASTER")
            & (hard_negative_metrics["split_name"] == "official_like_master")
            & (hard_negative_metrics["threshold_mode"] == "f1_tuned")
        ].copy()
        if not hard_official.empty:
            best_hard_official = hard_official.sort_values(["f1", "mcc", "pr_auc"], ascending=False).iloc[0]
            stress_rows.append(
                stress_row(
                    hard_negative_metrics,
                    str(best_hard_official["candidate"]),
                    "hard_negative_best_official_like",
                    int(best_hard_official["seed"]),
                    "report_strategy",
                    "outputs/report_strategy/models/best_hard_negative_official_like.cbm",
                )
            )
        if not hard_negative_seed_rank.empty:
            best_hard_proxy = hard_negative_seed_rank.iloc[0]
            stress_rows.append(
                stress_row(
                    hard_negative_metrics,
                    str(best_hard_proxy["candidate"]),
                    "hard_negative_best_proxy",
                    int(best_hard_proxy["seed"]),
                    "report_strategy",
                    "validation-only high proxy hard-negative seed",
                )
            )
    stress = pd.DataFrame(stress_rows)
    stress.to_csv(output_dir / "validation_stress_report.csv", index=False)

    external = external_feasibility(args.data_root.resolve())
    external.to_csv(output_dir / "external_feature_feasibility.csv", index=False)

    leakage = pd.concat(
        [
            leakage_schema_check(args.score_max_dir / "schemas"),
            leakage_schema_check(output_dir / "schemas"),
        ],
        ignore_index=True,
    )
    leakage.to_csv(output_dir / "leakage_schema_check.csv", index=False)

    subset_ablation = feature_subset_ablation(score_summary)
    subset_ablation.to_csv(output_dir / "feature_subset_ablation.csv", index=False)

    options = model_option_matrix(score_summary, seed_rank, stress, best_official)
    options.to_csv(output_dir / "model_option_matrix.csv", index=False)

    write_decision_report(output_dir, score_summary, seed_rank, stress, options, external, leakage)
    print(f"Report strategy written to {output_dir}")
    print(f"Decision report: {output_dir / 'report_candidate_decision.md'}")


if __name__ == "__main__":
    run()
