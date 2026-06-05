from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Artifact:
    source: Path
    target: Path
    artifact_type: str
    purpose: str
    copy: bool = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a curated unified score lab from local experiments and external repo review."
    )
    parser.add_argument("--root", default=ROOT, type=Path)
    parser.add_argument("--output-dir", default=Path("outputs/unified_score_lab"), type=Path)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def relative_to_root(path: Path, root: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(root.resolve()))
    except ValueError:
        return str(path)


def copy_artifact(artifact: Artifact, root: Path, output_dir: Path) -> dict[str, Any]:
    source = (root / artifact.source).resolve() if not artifact.source.is_absolute() else artifact.source
    target = output_dir / artifact.target
    row = {
        "source": relative_to_root(source, root),
        "target": relative_to_root(target, root),
        "artifact_type": artifact.artifact_type,
        "purpose": artifact.purpose,
        "copied": False,
        "exists": source.exists(),
        "size_bytes": None,
        "sha256": None,
    }
    if not source.exists():
        return row
    row["size_bytes"] = source.stat().st_size
    row["sha256"] = file_sha256(source)
    if artifact.copy:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        row["copied"] = True
    return row


def collect_artifacts(root: Path) -> list[Artifact]:
    artifacts = [
        Artifact(
            Path("outputs/score_max/models/best_leaderboard_proxy.cbm"),
            Path("models/best_leaderboard_proxy.cbm"),
            "model",
            "Primary score-max single model.",
        ),
        Artifact(
            Path("outputs/score_max/schemas/best_leaderboard_proxy.json"),
            Path("models/best_leaderboard_proxy.schema.json"),
            "schema",
            "Prediction schema for primary score-max model.",
        ),
        Artifact(
            Path("outputs/score_max/metrics/best_leaderboard_threshold_policy.json"),
            Path("models/best_leaderboard_threshold_policy.json"),
            "threshold_policy",
            "Threshold policy for primary score-max model.",
        ),
        Artifact(
            Path("outputs/report_strategy/models/best_hard_negative_official_like.cbm"),
            Path("models/best_hard_negative_official_like.cbm"),
            "model",
            "Official-like hard-negative specialist.",
        ),
        Artifact(
            Path("outputs/report_strategy/schemas/best_hard_negative_official_like.json"),
            Path("models/best_hard_negative_official_like.schema.json"),
            "schema",
            "Prediction schema for hard-negative specialist.",
        ),
        Artifact(
            Path("outputs/report_strategy/metrics/best_hard_negative_threshold_policy.json"),
            Path("models/best_hard_negative_threshold_policy.json"),
            "threshold_policy",
            "Threshold policy for hard-negative specialist.",
        ),
        Artifact(
            Path("outputs/score_max/ensemble_manifest.json"),
            Path("models/score_max_ensemble_manifest.json"),
            "ensemble_manifest",
            "Existing score-max weighted ensemble manifest.",
        ),
        Artifact(
            Path("outputs/report_strategy/model_option_matrix.csv"),
            Path("metrics/model_option_matrix.csv"),
            "metrics",
            "Report-strategy option matrix.",
        ),
        Artifact(
            Path("outputs/report_strategy/validation_stress_report.csv"),
            Path("metrics/validation_stress_report.csv"),
            "metrics",
            "Unified stress-test baseline.",
        ),
        Artifact(
            Path("outputs/report_strategy/leakage_schema_check.csv"),
            Path("metrics/leakage_schema_check.csv"),
            "leakage_check",
            "Existing leakage schema check.",
        ),
        Artifact(
            Path("outputs/score_max/metrics/candidate_summary.csv"),
            Path("metrics/score_max_candidate_summary.csv"),
            "metrics",
            "Score-max candidate summary.",
        ),
        Artifact(
            Path("outputs/score_max/metrics/leaderboard_seed_objectives.csv"),
            Path("metrics/score_max_leaderboard_seed_objectives.csv"),
            "metrics",
            "Score-max seed-level objective ranking.",
        ),
        Artifact(
            Path("outputs/report_strategy/metrics/hard_negative_candidate_summary.csv"),
            Path("metrics/hard_negative_candidate_summary.csv"),
            "metrics",
            "Hard-negative candidate summary.",
        ),
        Artifact(
            Path("outputs/report_strategy/report_candidate_decision.md"),
            Path("reports/report_candidate_decision.md"),
            "report",
            "Current report strategy decision.",
        ),
        Artifact(
            Path("outputs/score_max/acceptance_report.md"),
            Path("reports/score_max_acceptance_report.md"),
            "report",
            "Score-max acceptance report.",
        ),
        Artifact(
            Path("outputs/score_max/score_max_summary.md"),
            Path("reports/score_max_summary.md"),
            "report",
            "Score-max run summary.",
        ),
        Artifact(
            Path("outputs/external_repo_review/atakanal_saglikta_yz_review.md"),
            Path("external_repo/atakanal_saglikta_yz_review.md"),
            "external_review",
            "Friend repo inspection notes.",
        ),
        Artifact(
            Path("outputs/external_repo_review/atakanal_v6_master_smoke.csv"),
            Path("external_repo/atakanal_v6_master_smoke.csv"),
            "external_smoke",
            "Friend v6 smoke prediction on local MASTER train CSV.",
        ),
        Artifact(
            Path("external/saglikta-yz/run2_final/models/metadata.json"),
            Path("external_repo/run2_metadata.json"),
            "external_metadata",
            "Friend final v2 metadata; reference only.",
        ),
        Artifact(
            Path("external/saglikta-yz/run3_final/models/metadata.json"),
            Path("external_repo/run3_metadata.json"),
            "external_metadata",
            "Friend final v3 metadata; reference only.",
        ),
        Artifact(
            Path("external/saglikta-yz/run6_final/models/metadata.json"),
            Path("external_repo/run6_metadata.json"),
            "external_metadata",
            "Friend final v6 metadata; reference only.",
        ),
    ]
    for external_model in sorted((root / "external/saglikta-yz").glob("run*_final/models/*.cbm")):
        artifacts.append(
            Artifact(
                external_model,
                Path("external_repo/reference_models") / external_model.name,
                "external_reference_model",
                "Reference-only friend model; not used in final delivery due missing license.",
                copy=False,
            )
        )
    final_experiment = root / "outputs/unified_score_lab/experiments/night_run_final"
    if final_experiment.exists():
        for path in [
            final_experiment / "unified_score_boost_summary.md",
            final_experiment / "ensemble_manifest.json",
            final_experiment / "metrics/seed_objectives.csv",
            final_experiment / "metrics/candidate_summary.csv",
            final_experiment / "metrics/all_metrics.csv",
            final_experiment / "metrics/top_rate_diagnostic.csv",
            final_experiment / "metrics/optional_dependency_status.csv",
            final_experiment / "models/best_unified_single.cbm",
            final_experiment / "schemas/best_unified_single.json",
            final_experiment / "predictions/master_best_unified_single_smoke.csv",
            final_experiment / "predictions/master_unified_ensemble_smoke.csv",
        ]:
            artifacts.append(
                Artifact(
                    path,
                    Path("experiments/night_run_final") / path.relative_to(final_experiment),
                    "unified_night_experiment",
                    "Final clean unified score-boost experiment artifact.",
                    copy=False,
            )
            )
    final_decision = root / "outputs/unified_score_lab/reports/unified_score_lab_final_decision.md"
    if final_decision.exists():
        artifacts.append(
            Artifact(
                final_decision,
                Path("reports/unified_score_lab_final_decision.md"),
                "report",
                "Final unified score-lab decision note.",
                copy=False,
            )
        )
    return artifacts


def friend_metadata_summary(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((root / "external/saglikta-yz").glob("run*_final/models/metadata.json")):
        meta = read_json(path)
        features = meta.get("feature_cols", [])
        cats = meta.get("cat_cols", [])
        rows.append(
            {
                "source": relative_to_root(path, root),
                "model_name": meta.get("model_name"),
                "feature_count": len(features),
                "categorical_count": len(cats),
                "uses_panel_feature": "Panel" in features,
                "uses_variant_id_feature": "Variant_ID" in features,
                "uses_label_feature": "Label" in features,
                "drop_missing_threshold": meta.get("drop_missing_threshold"),
                "master_threshold": meta.get("thresholds", {}).get("panel_target_prevalence", {}).get("MASTER"),
                "kanser_threshold": meta.get("thresholds", {}).get("panel_target_prevalence", {}).get("KANSER"),
                "pah_threshold": meta.get("thresholds", {}).get("panel_target_prevalence", {}).get("PAH"),
                "cftr_threshold": meta.get("thresholds", {}).get("panel_target_prevalence", {}).get("CFTR"),
                "license_status": "missing_license_reference_only",
            }
        )
    return pd.DataFrame(rows)


def current_best_matrix(root: Path) -> pd.DataFrame:
    stress = read_csv(root / "outputs/report_strategy/validation_stress_report.csv")
    options = read_csv(root / "outputs/report_strategy/model_option_matrix.csv")
    rows = []
    if not stress.empty:
        for row in stress.to_dict("records"):
            rows.append(
                {
                    "group": "local_validation",
                    "name": row.get("option_label"),
                    "candidate": row.get("candidate"),
                    "status": "",
                    "balanced_master_f1": row.get("balanced_master_f1"),
                    "official_like_f1": row.get("official_like_f1"),
                    "official_like_mcc": row.get("official_like_mcc"),
                    "panel_mean_f1": row.get("panel_no_overlap_mean_f1"),
                    "kanser_f1": row.get("kanser_f1"),
                    "leaderboard_proxy": row.get("leaderboard_proxy"),
                    "risk_level": "",
                    "artifact": row.get("artifact"),
                }
            )
    if not options.empty:
        for row in options.to_dict("records"):
            rows.append(
                {
                    "group": "decision_option",
                    "name": row.get("option"),
                    "candidate": row.get("current_candidate"),
                    "status": row.get("status"),
                    "balanced_master_f1": None,
                    "official_like_f1": row.get("official_like_f1"),
                    "official_like_mcc": row.get("official_like_mcc"),
                    "panel_mean_f1": None,
                    "kanser_f1": row.get("kanser_f1"),
                    "leaderboard_proxy": row.get("leaderboard_proxy"),
                    "risk_level": row.get("risk_level"),
                    "artifact": row.get("artifact"),
                }
            )
    seed_objectives = read_csv(root / "outputs/unified_score_lab/experiments/night_run_final/metrics/seed_objectives.csv")
    if not seed_objectives.empty:
        picks = {
            "unified_night_best_balanced_seed": seed_objectives.iloc[0],
            "unified_night_best_proxy_seed": seed_objectives.loc[seed_objectives["leaderboard_proxy"].idxmax()],
            "unified_night_best_official_like_seed": seed_objectives.loc[seed_objectives["official_like_f1"].idxmax()],
        }
        for name, row in picks.items():
            rows.append(
                {
                    "group": "unified_night_final",
                    "name": name,
                    "candidate": row.get("candidate"),
                    "status": "clean_final_run",
                    "balanced_master_f1": row.get("balanced_master_f1"),
                    "official_like_f1": row.get("official_like_f1"),
                    "official_like_mcc": row.get("official_like_mcc"),
                    "panel_mean_f1": row.get("panel_no_overlap_default_mean_f1"),
                    "kanser_f1": row.get("kanser_f1"),
                    "leaderboard_proxy": row.get("leaderboard_proxy"),
                    "risk_level": "main_eligible" if bool(row.get("eligible_main")) else "guardrail_risk",
                    "artifact": "outputs/unified_score_lab/experiments/night_run_final",
                }
            )
    return pd.DataFrame(rows)


def readme_text(best: pd.DataFrame, friend: pd.DataFrame) -> str:
    def value_for(name: str, col: str) -> str:
        subset = best[best["name"] == name]
        if subset.empty or pd.isna(subset.iloc[0].get(col)):
            return "n/a"
        return f"{float(subset.iloc[0][col]):.4f}"

    lines = [
        "# Unified Score Lab",
        "",
        "Bu klasör bizim tüm güçlü yerel denemeleri, rapor stratejisini ve arkadaş repo incelemesini tek yerden izlemek için üretildi.",
        "",
        "## Güncel Çıpalar",
        "",
        f"- Ana skor modeli proxy: `{value_for('score_max_best_leaderboard_proxy', 'leaderboard_proxy')}`.",
        f"- Ana skor modeli official-like F1/MCC: `{value_for('score_max_best_leaderboard_proxy', 'official_like_f1')}` / `{value_for('score_max_best_leaderboard_proxy', 'official_like_mcc')}`.",
        f"- Ana skor modeli KANSER F1: `{value_for('score_max_best_leaderboard_proxy', 'kanser_f1')}`.",
        f"- Hard-negative official-like F1/MCC: `{value_for('hard_negative_best_official_like', 'official_like_f1')}` / `{value_for('hard_negative_best_official_like', 'official_like_mcc')}`.",
        f"- Diagnostic high proxy: `{value_for('hard_negative_best_proxy', 'leaderboard_proxy')}`.",
        f"- Yeni unified balanced aday proxy: `{value_for('unified_night_best_balanced_seed', 'leaderboard_proxy')}`.",
        f"- Yeni unified balanced official-like F1/MCC: `{value_for('unified_night_best_balanced_seed', 'official_like_f1')}` / `{value_for('unified_night_best_balanced_seed', 'official_like_mcc')}`.",
        f"- Yeni unified balanced KANSER F1: `{value_for('unified_night_best_balanced_seed', 'kanser_f1')}`.",
        f"- Yeni unified en yüksek proxy: `{value_for('unified_night_best_proxy_seed', 'leaderboard_proxy')}`.",
        f"- Yeni unified en yüksek official-like F1/MCC: `{value_for('unified_night_best_official_like_seed', 'official_like_f1')}` / `{value_for('unified_night_best_official_like_seed', 'official_like_mcc')}`.",
        "",
        "## İçerik",
        "",
        "- `models/`: seçili yerel model, schema ve threshold policy dosyaları.",
        "- `metrics/`: birleşik skor matrisi, stress report, leakage check ve arkadaş repo metadata özeti.",
        "- `reports/`: mevcut karar notları ve run summary dosyaları.",
        "- `external_repo/`: arkadaş repo incelemesi ve metadata; final teslimde doğrudan kullanılmayan referanslar.",
        "- `experiments/`: yeni geniş gece skor yükseltme denemeleri.",
        "",
        "## Lisans Notu",
        "",
        "Arkadaş repoda lisans dosyası yok. Bu yüzden dış repo modelleri ana teslim hattına dahil edilmeyecek; sadece fikir ve referans olarak tutulacak.",
        "",
        "## Arkadaş Repo Metadata Özeti",
        "",
    ]
    if friend.empty:
        lines.append("Arkadaş repo metadata bulunamadı.")
    else:
        lines.extend(
            [
                "| model | features | cats | panel_feature | license |",
                "| --- | ---: | ---: | --- | --- |",
            ]
        )
        for row in friend.to_dict("records"):
            lines.append(
                f"| {row['model_name']} | {row['feature_count']} | {row['categorical_count']} | {row['uses_panel_feature']} | {row['license_status']} |"
            )
    lines.extend(
        [
            "",
            "## Yeniden Üretim",
            "",
            "```bash",
            ".venv/bin/python src/build_unified_score_lab.py --root . --output-dir outputs/unified_score_lab",
            ".venv/bin/python src/unified_score_boost_experiments.py --data-root . --output-dir outputs/unified_score_lab/experiments/night_run_final --screen-configs 32 --screen-seeds 4 --final-top-configs 10 --final-seeds 8 --ensemble-pool-size 7",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output_dir = (root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir
    for path in [
        output_dir / "models",
        output_dir / "metrics",
        output_dir / "reports",
        output_dir / "external_repo",
        output_dir / "experiments",
    ]:
        path.mkdir(parents=True, exist_ok=True)

    artifacts = collect_artifacts(root)
    manifest_rows = [copy_artifact(artifact, root, output_dir) for artifact in artifacts]
    write_json(
        output_dir / "manifest.json",
        {
            "lab_dir": relative_to_root(output_dir, root),
            "selection_policy": "curated_plus_index",
            "external_repo_policy": "reference_only_due_missing_license",
            "artifacts": manifest_rows,
        },
    )
    pd.DataFrame(manifest_rows).to_csv(output_dir / "metrics/artifact_manifest.csv", index=False)

    friend = friend_metadata_summary(root)
    friend.to_csv(output_dir / "metrics/friend_repo_metadata_summary.csv", index=False)

    best = current_best_matrix(root)
    best.to_csv(output_dir / "metrics/unified_model_matrix.csv", index=False)
    (output_dir / "current_best_summary.md").write_text(readme_text(best, friend), encoding="utf-8")
    shutil.copy2(output_dir / "current_best_summary.md", output_dir / "README.md")

    print(f"Unified score lab written to {output_dir}")
    print(f"Artifacts indexed: {len(manifest_rows)}")


if __name__ == "__main__":
    main()
