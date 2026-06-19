from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import auc, precision_recall_curve


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "pdr_artifacts_son"
RUN = ROOT / "ensemble" / "seyitkaangunes_06.06.2026-15.19_lgbm_allowfn_pdr_tree_blend"
LIGHTGBM_RUN = ROOT / "lightgbm" / "seyitkaangunes_06.06.2026-15.17_pdrtree"
ORDER = ["MASTER", "KANSER", "PAH", "CFTR"]


def copy_model_params() -> None:
    source_runs = {
        "tree_blend_search": RUN / "model_params.json",
        "lightgbm_pdr": LIGHTGBM_RUN / "model_params.json",
        "xgboost_28_05": ROOT / "xgboost" / "seyitkaangunes_28.05.2026-00.35" / "model_params.json",
        "extratrees_28_05": ROOT / "extratrees" / "seyitkaangunes_28.05.2026-00.40" / "model_params.json",
        "randomforest_28_05": ROOT / "randomforest" / "seyitkaangunes_28.05.2026-00.45" / "model_params.json",
    }
    params_dir = ARTIFACT / "model_params"
    params_dir.mkdir(exist_ok=True)
    rows = []
    for name, src in source_runs.items():
        dst_name = f"{name}_model_params.json"
        exists = src.exists()
        if exists:
            shutil.copyfile(src, params_dir / dst_name)
        rows.append(
            {
                "source": name,
                "source_path": str(src),
                "artifact_copy": f"model_params/{dst_name}" if exists else "",
                "available": bool(exists),
            }
        )
    pd.DataFrame(rows).to_csv(ARTIFACT / "tables" / "pdr_son_source_model_params.csv", index=False)


def write_comparison_tables() -> None:
    panel = pd.read_csv(ARTIFACT / "tables" / "pdr_son_normal_f1_panel_metrics.csv")
    old_panel = pd.read_csv(ARTIFACT / "tables" / "pdr_selected_model_panel_metrics.csv").set_index("panel")
    contents = panel[
        [
            "panel",
            "model_label",
            "candidate",
            "weights_json",
            "threshold",
            "f1",
            "mcc",
            "accuracy",
            "fold_valid_f1_mean",
            "fp",
            "fn",
            "tp",
            "tn",
            "train_f1_mean_note",
        ]
    ].copy()
    contents.to_csv(ARTIFACT / "tables" / "pdr_son_model_contents.csv", index=False)

    rows = []
    for _, row in panel.iterrows():
        base = old_panel.loc[row.panel]
        rows.append(
            {
                "panel": row.panel,
                "old_model": "selected_00_58_fn0",
                "son_model": row.model_label,
                "son_candidate": row.candidate,
                "old_f1": base.f1,
                "son_f1": row.f1,
                "delta_f1": row.f1 - base.f1,
                "old_mcc": base.mcc,
                "son_mcc": row.mcc,
                "delta_mcc": row.mcc - base.mcc,
                "old_accuracy": base.accuracy,
                "son_accuracy": row.accuracy,
                "delta_accuracy": row.accuracy - base.accuracy,
                "old_f1_prior_80": base.f1_prior_80,
                "son_f1_prior_80": row.f1_prior_80,
                "delta_f1_prior_80": row.f1_prior_80 - base.f1_prior_80,
                "old_mcc_prior_80": base.mcc_prior_80,
                "son_mcc_prior_80": row.mcc_prior_80,
                "delta_mcc_prior_80": row.mcc_prior_80 - base.mcc_prior_80,
                "old_fp": int(base.fp),
                "son_fp": int(row.fp),
                "delta_fp": int(row.fp) - int(base.fp),
                "old_fn": int(base.fn),
                "son_fn": int(row.fn),
                "delta_fn": int(row.fn) - int(base.fn),
            }
        )
    pd.DataFrame(rows).to_csv(ARTIFACT / "tables" / "pdr_son_panel_comparison_vs_original.csv", index=False)


def write_graphs() -> None:
    panel = pd.read_csv(ARTIFACT / "tables" / "pdr_son_normal_f1_panel_metrics.csv")
    pred = pd.read_csv(ARTIFACT / "tables" / "pdr_son_normal_f1_selected_predictions.csv")
    old_panel = pd.read_csv(ARTIFACT / "tables" / "pdr_selected_model_panel_metrics.csv").set_index("panel")
    fig_dir = ARTIFACT / "figures"
    rr_fig_dir = ARTIFACT / "report_ready" / "figures"
    fig_dir.mkdir(exist_ok=True)
    rr_fig_dir.mkdir(parents=True, exist_ok=True)

    colors = {"MASTER": "#4c78a8", "KANSER": "#f58518", "PAH": "#54a24b", "CFTR": "#b279a2"}

    def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
        candidates = [
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        ]
        for candidate in candidates:
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
        return ImageFont.load_default()

    def save_both(image: Image.Image, names: list[Path]) -> None:
        for dst in names:
            image.save(dst)

    def draw_axes(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str = "") -> None:
        left, top, right, bottom = box
        draw.rectangle([left, top, right, bottom], outline="#d1d5db", width=1)
        for i in range(1, 5):
            y = bottom - int((bottom - top) * i / 5)
            draw.line([left, y, right, y], fill="#e5e7eb", width=1)
        if title:
            draw.text((left, top - 26), title, fill="#111827", font=font(18, True))

    # Model comparison bars.
    image = Image.new("RGB", (1200, 720), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 30), "PDR Son Selection vs Original - Normal F1", fill="#111827", font=font(30, True))
    plot = (90, 110, 1120, 600)
    draw_axes(draw, plot)
    old_vals = [float(old_panel.loc[p].f1) for p in ORDER]
    new_vals = [float(panel[panel.panel.eq(p)].iloc[0].f1) for p in ORDER]
    y_min, y_max = 0.86, 0.98
    left, top, right, bottom = plot
    group_w = (right - left) / len(ORDER)
    for idx, (panel_name, old_v, new_v) in enumerate(zip(ORDER, old_vals, new_vals)):
        cx = left + group_w * idx + group_w / 2
        for offset, value, color, label in [(-22, old_v, "#9aa0a6", "old"), (22, new_v, "#2563eb", "son")]:
            bar_h = (value - y_min) / (y_max - y_min) * (bottom - top)
            x0 = int(cx + offset - 18)
            x1 = int(cx + offset + 18)
            y0 = int(bottom - bar_h)
            draw.rectangle([x0, y0, x1, bottom], fill=color)
            if label == "son":
                draw.text((x0 - 8, y0 - 24), f"{value:.3f}", fill="#111827", font=font(14))
        draw.text((int(cx - 34), bottom + 16), panel_name, fill="#111827", font=font(16, True))
    draw.rectangle([840, 52, 864, 76], fill="#9aa0a6")
    draw.text((874, 52), "Original PDR", fill="#111827", font=font(16))
    draw.rectangle([840, 82, 864, 106], fill="#2563eb")
    draw.text((874, 82), "Son selection", fill="#111827", font=font(16))
    for dst in [fig_dir / "pdr_son_model_comparison.png", rr_fig_dir / "05_son_model_comparison.png"]:
        image.save(dst)

    # Confusion matrices.
    image = Image.new("RGB", (1200, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 30), "PDR Son Selection - Confusion Matrices", fill="#111827", font=font(30, True))
    boxes = [(90, 120, 520, 430), (680, 120, 1110, 430), (90, 540, 520, 850), (680, 540, 1110, 850)]
    for box, panel_name in zip(boxes, ORDER):
        row = panel[panel.panel.eq(panel_name)].iloc[0]
        mat = np.array([[int(row.tn), int(row.fp)], [int(row.fn), int(row.tp)]])
        x0, y0, x1, y1 = box
        draw.text((x0, y0 - 34), panel_name, fill="#111827", font=font(22, True))
        cell_w = (x1 - x0) // 2
        cell_h = (y1 - y0) // 2
        max_value = max(mat.max(), 1)
        for i in range(2):
            for j in range(2):
                value = int(mat[i, j])
                intensity = 245 - int(130 * value / max_value)
                fill = (intensity, intensity + 4 if intensity < 250 else 250, 255)
                cx0 = x0 + j * cell_w
                cy0 = y0 + i * cell_h
                draw.rectangle([cx0, cy0, cx0 + cell_w, cy0 + cell_h], fill=fill, outline="#1f2937", width=2)
                draw.text((cx0 + cell_w // 2 - 18, cy0 + cell_h // 2 - 12), str(value), fill="#111827", font=font(24, True))
        draw.text((x0 + 80, y1 + 12), "Pred 0", fill="#111827", font=font(15))
        draw.text((x0 + cell_w + 80, y1 + 12), "Pred 1", fill="#111827", font=font(15))
        draw.text((x0 - 70, y0 + 60), "True 0", fill="#111827", font=font(15))
        draw.text((x0 - 70, y0 + cell_h + 60), "True 1", fill="#111827", font=font(15))
    save_both(image, [fig_dir / "pdr_son_confusion_matrices.png", rr_fig_dir / "06_son_confusion_matrices.png"])

    # PR curves.
    image = Image.new("RGB", (1100, 760), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 30), "PDR Son Selection - PR Curves", fill="#111827", font=font(30, True))
    plot = (90, 110, 900, 660)
    draw_axes(draw, plot)
    pr_rows = []
    for legend_idx, panel_name in enumerate(ORDER):
        group = pred[pred.panel.eq(panel_name)]
        precision, recall, thresholds = precision_recall_curve(group.y_true, group.y_prob)
        pr_auc = auc(recall, precision)
        points = []
        for rec, prec in zip(recall, precision):
            x = plot[0] + rec * (plot[2] - plot[0])
            y = plot[3] - prec * (plot[3] - plot[1])
            points.append((int(x), int(y)))
        if len(points) > 1:
            draw.line(points, fill=colors[panel_name], width=4)
        draw.rectangle([930, 130 + legend_idx * 34, 952, 152 + legend_idx * 34], fill=colors[panel_name])
        draw.text((962, 126 + legend_idx * 34), f"{panel_name} AUC={pr_auc:.3f}", fill="#111827", font=font(16))
        for idx in range(len(precision)):
            pr_rows.append(
                {
                    "panel": panel_name,
                    "recall": float(recall[idx]),
                    "precision": float(precision[idx]),
                    "threshold": float(thresholds[idx]) if idx < len(thresholds) else "",
                }
            )
    draw.text((460, 690), "Recall", fill="#111827", font=font(18, True))
    draw.text((14, 360), "Precision", fill="#111827", font=font(18, True))
    save_both(image, [fig_dir / "pdr_son_pr_curves.png", rr_fig_dir / "07_son_pr_curves.png"])
    pd.DataFrame(pr_rows).to_csv(ARTIFACT / "tables" / "pdr_son_pr_curve_points.csv", index=False)

    # Threshold sweep.
    image = Image.new("RGB", (1200, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 30), "PDR Son Selection - Threshold Sweep", fill="#111827", font=font(30, True))
    threshold_rows = []
    boxes = [(90, 120, 520, 430), (680, 120, 1110, 430), (90, 540, 520, 850), (680, 540, 1110, 850)]
    for box, panel_name in zip(boxes, ORDER):
        group = pred[pred.panel.eq(panel_name)]
        thresholds = np.unique(np.quantile(group.y_prob, np.linspace(0, 1, 101)))
        y_true = group.y_true.to_numpy(dtype=int)
        y_prob = group.y_prob.to_numpy(dtype=float)
        f1s = []
        for threshold in thresholds:
            yhat = (y_prob >= threshold).astype(int)
            tp = int(((yhat == 1) & (y_true == 1)).sum())
            fp = int(((yhat == 1) & (y_true == 0)).sum())
            fn = int(((yhat == 0) & (y_true == 1)).sum())
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            f1s.append(f1)
            threshold_rows.append({"panel": panel_name, "threshold": float(threshold), "f1": float(f1), "tp": tp, "fp": fp, "fn": fn})
        selected_t = float(panel[panel.panel.eq(panel_name)].iloc[0].threshold)
        draw_axes(draw, box, panel_name)
        x0, y0, x1, y1 = box
        t_min, t_max = float(thresholds.min()), float(thresholds.max())
        f_min, f_max = max(0.0, min(f1s) - 0.02), min(1.0, max(f1s) + 0.02)
        points = []
        for threshold, f1 in zip(thresholds, f1s):
            x = x0 + (threshold - t_min) / max(1e-9, t_max - t_min) * (x1 - x0)
            y = y1 - (f1 - f_min) / max(1e-9, f_max - f_min) * (y1 - y0)
            points.append((int(x), int(y)))
        if len(points) > 1:
            draw.line(points, fill=colors[panel_name], width=3)
        sx = int(x0 + (selected_t - t_min) / max(1e-9, t_max - t_min) * (x1 - x0))
        draw.line([sx, y0, sx, y1], fill="#111827", width=2)
        draw.text((x0, y1 + 10), "threshold", fill="#111827", font=font(14))
        draw.text((x0 - 34, y0 + 10), "F1", fill="#111827", font=font(14))
    save_both(image, [fig_dir / "pdr_son_threshold_sweep.png", rr_fig_dir / "08_son_threshold_sweep.png"])
    pd.DataFrame(threshold_rows).to_csv(ARTIFACT / "tables" / "pdr_son_threshold_sweep.csv", index=False)


def update_summary_and_manifest() -> None:
    summary_path = ARTIFACT / "PDR_ARTIFACT_SUMMARY.md"
    summary = summary_path.read_text(encoding="utf-8")
    block = """## Paket Tamamlama Kontrolü

Bu son pakette aşağıdaki öğeler doğrudan klasör içinde yer alır:

- Karşılaştırma sonuçları: `tables/pdr_son_panel_comparison_vs_original.csv`, `tables/pdr_son_macro_comparison_vs_original.csv`, `tables/pdr_son_tree_candidate_scores.csv`
- Son model tahminleri ve metrikleri: `tables/pdr_son_normal_f1_selected_predictions.csv`, `tables/pdr_son_normal_f1_panel_metrics.csv`, `tables/pdr_son_normal_f1_model_comparison_summary.csv`
- Model içerikleri/ağırlıkları: `tables/pdr_son_model_contents.csv`
- Model parametre kopyaları: `model_params/` klasörü ve `tables/pdr_son_source_model_params.csv`
- Son seçime göre grafikler: `figures/pdr_son_model_comparison.png`, `figures/pdr_son_confusion_matrices.png`, `figures/pdr_son_pr_curves.png`, `figures/pdr_son_threshold_sweep.png`
- Rapor hazır son grafikler: `report_ready/figures/05_son_model_comparison.png`, `06_son_confusion_matrices.png`, `07_son_pr_curves.png`, `08_son_threshold_sweep.png`

Not: `Train F1 Mean` son OOF probability blend seçimleri için hesaplanamaz; çünkü train-fold tahminleri kaynak runlarda kaydedilmedi. Bu nedenle ilgili tabloda `not_available_oof_probability_blend` olarak işaretlenmiştir.

"""
    if "## Paket Tamamlama Kontrolü" not in summary:
        summary = summary.replace("## Son Üretilen Ek Dosyalar\n", block + "## Son Üretilen Ek Dosyalar\n")
    summary_path.write_text(summary, encoding="utf-8")

    readme_path = ARTIFACT / "report_ready" / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    if "05_son_model_comparison.png" not in readme:
        readme += """

## Son Paket Ekleri

- `figures/05_son_model_comparison.png`
- `figures/06_son_confusion_matrices.png`
- `figures/07_son_pr_curves.png`
- `figures/08_son_threshold_sweep.png`
- `tables/04_report_son_normal_f1_metrics.csv`
"""
    readme_path.write_text(readme, encoding="utf-8")

    manifest_path = ARTIFACT / "pdr_artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["generated_files"] = sorted(str(path.relative_to(ARTIFACT)).replace("\\", "/") for path in ARTIFACT.rglob("*") if path.is_file())
    manifest["completion_check"] = {
        "comparison_results": True,
        "graphs_for_final_selection": True,
        "model_contents_weights": True,
        "source_model_params_copied": True,
        "actual_binary_models_copied": False,
        "binary_model_note": "Report artifact includes parameter payloads and blend weights, not trained binary model objects.",
        "train_f1_mean_available": False,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    copy_model_params()
    write_comparison_tables()
    write_graphs()
    update_summary_and_manifest()
    print(ARTIFACT)


if __name__ == "__main__":
    main()
