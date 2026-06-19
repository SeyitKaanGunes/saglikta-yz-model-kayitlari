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
DEEP_MCC_RUN = ROOT / "ensemble" / "seyitkaangunes_18.06.2026-21.09_deep_transforms_mcc_pdr_weightopt"
DEEP_F1_RUN = ROOT / "ensemble" / "seyitkaangunes_18.06.2026-21.05_deep_transforms_f1_pdr_weightopt"
DEEP_F1_PRIOR_RUN = ROOT / "ensemble" / "seyitkaangunes_18.06.2026-21.12_deep_transforms_f1prior_pdr_weightopt"
LOFO_RUN = ROOT / "ensemble" / "seyitkaangunes_18.06.2026-21.18_deep_mcc_pdr_lofo_weightopt"
FIXED_LOFO_MCC_RUN = ROOT / "ensemble" / "seyitkaangunes_18.06.2026-21.35_mcc_pdr_fixed_weight_lofo"
FIXED_LOFO_F1_RUN = ROOT / "ensemble" / "seyitkaangunes_18.06.2026-21.36_f1_pdr_fixed_weight_lofo"
ORDER = ["MASTER", "KANSER", "PAH", "CFTR"]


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


def copy_run_outputs() -> None:
    tables = ARTIFACT / "tables"
    params = ARTIFACT / "model_params"
    tables.mkdir(exist_ok=True)
    params.mkdir(exist_ok=True)

    copy_map = {
        DEEP_MCC_RUN / "summary_all_objectives.csv": tables / "pdr_deep_weightopt_summary_mccprior.csv",
        DEEP_MCC_RUN / "panel_metrics_all_objectives.csv": tables / "pdr_deep_weightopt_best_balanced_panel_metrics.csv",
        DEEP_MCC_RUN / "predictions_all_objectives.csv": tables / "pdr_deep_weightopt_predictions_mccprior.csv",
        DEEP_MCC_RUN / "model_params.json": params / "pdr_deep_weightopt_transforms_mccprior_model_params.json",
        DEEP_F1_RUN / "summary_all_objectives.csv": tables / "pdr_deep_weightopt_summary_f1.csv",
        DEEP_F1_RUN / "panel_metrics_all_objectives.csv": tables / "pdr_deep_weightopt_panel_metrics_f1.csv",
        DEEP_F1_RUN / "predictions_all_objectives.csv": tables / "pdr_deep_weightopt_predictions_f1.csv",
        DEEP_F1_RUN / "model_params.json": params / "pdr_deep_weightopt_transforms_f1_model_params.json",
        DEEP_F1_PRIOR_RUN / "summary_all_objectives.csv": tables / "pdr_deep_weightopt_summary_f1prior.csv",
        DEEP_F1_PRIOR_RUN / "panel_metrics_all_objectives.csv": tables / "pdr_deep_weightopt_panel_metrics_f1prior.csv",
        DEEP_F1_PRIOR_RUN / "predictions_all_objectives.csv": tables / "pdr_deep_weightopt_predictions_f1prior.csv",
        DEEP_F1_PRIOR_RUN / "model_params.json": params / "pdr_deep_weightopt_transforms_f1prior_model_params.json",
        LOFO_RUN / "summary_holdout_macro.csv": tables / "pdr_deep_weightopt_lofo_summary_macro.csv",
        LOFO_RUN / "panel_holdout_summary.csv": tables / "pdr_deep_weightopt_lofo_panel_summary.csv",
        LOFO_RUN / "fold_holdout_metrics.csv": tables / "pdr_deep_weightopt_lofo_fold_metrics.csv",
        LOFO_RUN / "fold_holdout_predictions.csv": tables / "pdr_deep_weightopt_lofo_predictions.csv",
        LOFO_RUN / "model_params.json": params / "pdr_deep_weightopt_lofo_model_params.json",
        FIXED_LOFO_MCC_RUN / "fixed_weight_lofo_summary.csv": tables / "pdr_fixed_weight_lofo_mcc_summary.csv",
        FIXED_LOFO_MCC_RUN / "fixed_weight_lofo_panel_summary.csv": tables / "pdr_fixed_weight_lofo_mcc_panel_summary.csv",
        FIXED_LOFO_MCC_RUN / "fixed_weight_lofo_fold_metrics.csv": tables / "pdr_fixed_weight_lofo_mcc_fold_metrics.csv",
        FIXED_LOFO_MCC_RUN / "fixed_weight_lofo_predictions.csv": tables / "pdr_fixed_weight_lofo_mcc_predictions.csv",
        FIXED_LOFO_MCC_RUN / "model_params.json": params / "pdr_fixed_weight_lofo_mcc_model_params.json",
        FIXED_LOFO_F1_RUN / "fixed_weight_lofo_summary.csv": tables / "pdr_fixed_weight_lofo_f1_summary.csv",
        FIXED_LOFO_F1_RUN / "fixed_weight_lofo_panel_summary.csv": tables / "pdr_fixed_weight_lofo_f1_panel_summary.csv",
        FIXED_LOFO_F1_RUN / "fixed_weight_lofo_fold_metrics.csv": tables / "pdr_fixed_weight_lofo_f1_fold_metrics.csv",
        FIXED_LOFO_F1_RUN / "fixed_weight_lofo_predictions.csv": tables / "pdr_fixed_weight_lofo_f1_predictions.csv",
        FIXED_LOFO_F1_RUN / "model_params.json": params / "pdr_fixed_weight_lofo_f1_model_params.json",
    }
    for src, dst in copy_map.items():
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copyfile(src, dst)


def comparison_rows() -> pd.DataFrame:
    previous_son = pd.read_csv(ARTIFACT / "tables" / "pdr_son_normal_f1_model_comparison_summary.csv")
    previous_son = previous_son[previous_son["scope"].eq("macro_equal_panel")].iloc[0]
    previous_transform = pd.read_csv(ARTIFACT / "tables" / "pdr_weightopt_transforms_comparison_vs_son.csv")
    best_previous_transform = previous_transform.sort_values(
        ["macro_f1", "macro_f1_prior_80", "macro_mcc_prior_80"],
        ascending=False,
    ).iloc[0]

    runs = [
        ("deep_transform_weightopt_mcc_prior_80", "mcc_prior_80", DEEP_MCC_RUN),
        ("deep_transform_weightopt_f1", "f1", DEEP_F1_RUN),
        ("deep_transform_weightopt_f1_prior_80", "f1_prior_80", DEEP_F1_PRIOR_RUN),
    ]
    rows: list[dict[str, object]] = []
    for candidate, objective, run in runs:
        summary = pd.read_csv(run / "summary_all_objectives.csv").iloc[0]
        rows.append(
            {
                "candidate": candidate,
                "objective": objective,
                "macro_f1": float(summary["f1"]),
                "delta_macro_f1_vs_son": float(summary["f1"]) - float(previous_son["f1"]),
                "delta_macro_f1_vs_best_previous_transform": float(summary["f1"]) - float(best_previous_transform["macro_f1"]),
                "macro_f1_prior_80": float(summary["f1_prior_80"]),
                "delta_macro_f1_prior_80_vs_son": float(summary["f1_prior_80"]) - float(previous_son["f1_prior_80"]),
                "delta_macro_f1_prior_80_vs_best_previous_transform": float(summary["f1_prior_80"])
                - float(best_previous_transform["macro_f1_prior_80"]),
                "macro_mcc_prior_80": float(summary["mcc_prior_80"]),
                "delta_macro_mcc_prior_80_vs_son": float(summary["mcc_prior_80"]) - float(previous_son["mcc_prior_80"]),
                "delta_macro_mcc_prior_80_vs_best_previous_transform": float(summary["mcc_prior_80"])
                - float(best_previous_transform["macro_mcc_prior_80"]),
                "macro_specificity": float(summary["specificity"]),
                "pooled_fp": int(summary["fp"]),
                "delta_fp_vs_son": int(summary["fp"]) - int(previous_son["fp"]),
                "delta_fp_vs_best_previous_transform": int(summary["fp"]) - int(best_previous_transform["pooled_fp"]),
                "pooled_fn": int(summary["fn"]),
                "delta_fn_vs_son": int(summary["fn"]) - int(previous_son["fn"]),
                "delta_fn_vs_best_previous_transform": int(summary["fn"]) - int(best_previous_transform["pooled_fn"]),
                "run_dir": str(run),
            }
        )
    out = pd.DataFrame(rows).sort_values(["macro_f1", "macro_f1_prior_80", "macro_mcc_prior_80"], ascending=False)
    out.to_csv(ARTIFACT / "tables" / "pdr_deep_weightopt_comparison_vs_previous.csv", index=False)
    return out


def write_model_contents() -> None:
    panel = pd.read_csv(DEEP_MCC_RUN / "panel_metrics_all_objectives.csv")
    contents = panel[
        [
            "objective",
            "panel",
            "candidate",
            "compact_weights_json",
            "weights_json",
            "threshold",
            "f1",
            "mcc",
            "accuracy",
            "f1_prior_80",
            "mcc_prior_80",
            "fp",
            "fn",
            "tp",
            "tn",
            "optimizer_nfev",
        ]
    ].copy()
    contents.insert(0, "model_id", "deep_transform_weightopt_mcc_prior_80")
    contents.to_csv(ARTIFACT / "tables" / "pdr_deep_weightopt_model_contents.csv", index=False)


def draw_axes(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str = "") -> None:
    left, top, right, bottom = box
    draw.rectangle([left, top, right, bottom], outline="#d1d5db", width=1)
    for i in range(1, 5):
        y = bottom - int((bottom - top) * i / 5)
        draw.line([left, y, right, y], fill="#e5e7eb", width=1)
    if title:
        draw.text((left, top - 26), title, fill="#111827", font=font(18, True))


def save_to_fig_dirs(image: Image.Image, figure_name: str, report_name: str) -> None:
    fig_dir = ARTIFACT / "figures"
    rr_dir = ARTIFACT / "report_ready" / "figures"
    fig_dir.mkdir(exist_ok=True)
    rr_dir.mkdir(parents=True, exist_ok=True)
    image.save(fig_dir / figure_name)
    image.save(rr_dir / report_name)


def write_graphs() -> None:
    panel = pd.read_csv(DEEP_MCC_RUN / "panel_metrics_all_objectives.csv")
    pred = pd.read_csv(DEEP_MCC_RUN / "predictions_all_objectives.csv")
    previous = pd.read_csv(ARTIFACT / "tables" / "pdr_weightopt_transforms_best_normal_f1_panel_metrics.csv")
    previous = previous.set_index("panel")
    colors = {"MASTER": "#4c78a8", "KANSER": "#f58518", "PAH": "#54a24b", "CFTR": "#b279a2"}

    image = Image.new("RGB", (1240, 720), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 30), "PDR Deep Transform WeightOpt vs Previous Transform", fill="#111827", font=font(28, True))
    plot = (90, 120, 1130, 600)
    draw_axes(draw, plot)
    y_min, y_max = 0.88, 0.98
    left, top, right, bottom = plot
    group_w = (right - left) / len(ORDER)
    for idx, panel_name in enumerate(ORDER):
        prev_f1 = float(previous.loc[panel_name, "f1"])
        new_f1 = float(panel[panel["panel"].eq(panel_name)].iloc[0]["f1"])
        cx = left + group_w * idx + group_w / 2
        for offset, value, color in [(-22, prev_f1, "#9aa0a6"), (22, new_f1, "#2563eb")]:
            bar_h = (value - y_min) / (y_max - y_min) * (bottom - top)
            x0 = int(cx + offset - 18)
            x1 = int(cx + offset + 18)
            y0 = int(bottom - bar_h)
            draw.rectangle([x0, y0, x1, bottom], fill=color)
            if color == "#2563eb":
                draw.text((x0 - 8, y0 - 24), f"{value:.3f}", fill="#111827", font=font(14))
        draw.text((int(cx - 34), bottom + 16), panel_name, fill="#111827", font=font(16, True))
    draw.rectangle([830, 58, 854, 82], fill="#9aa0a6")
    draw.text((864, 58), "Previous transform best", fill="#111827", font=font(16))
    draw.rectangle([830, 88, 854, 112], fill="#2563eb")
    draw.text((864, 88), "Deep mcc_prior_80", fill="#111827", font=font(16))
    save_to_fig_dirs(image, "pdr_deep_weightopt_model_comparison.png", "09_deep_weightopt_model_comparison.png")

    image = Image.new("RGB", (1200, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 30), "PDR Deep Transform WeightOpt - Confusion Matrices", fill="#111827", font=font(28, True))
    boxes = [(90, 120, 520, 430), (680, 120, 1110, 430), (90, 540, 520, 850), (680, 540, 1110, 850)]
    for box, panel_name in zip(boxes, ORDER):
        row = panel[panel["panel"].eq(panel_name)].iloc[0]
        mat = np.array([[int(row.tn), int(row.fp)], [int(row.fn), int(row.tp)]])
        x0, y0, x1, y1 = box
        draw.text((x0, y0 - 34), panel_name, fill="#111827", font=font(22, True))
        cell_w = (x1 - x0) // 2
        cell_h = (y1 - y0) // 2
        max_value = max(int(mat.max()), 1)
        for i in range(2):
            for j in range(2):
                value = int(mat[i, j])
                intensity = 245 - int(130 * value / max_value)
                fill = (intensity, min(255, intensity + 4), 255)
                cx0 = x0 + j * cell_w
                cy0 = y0 + i * cell_h
                draw.rectangle([cx0, cy0, cx0 + cell_w, cy0 + cell_h], fill=fill, outline="#1f2937", width=2)
                draw.text((cx0 + cell_w // 2 - 18, cy0 + cell_h // 2 - 12), str(value), fill="#111827", font=font(24, True))
    save_to_fig_dirs(image, "pdr_deep_weightopt_confusion_matrices.png", "10_deep_weightopt_confusion_matrices.png")

    image = Image.new("RGB", (1100, 760), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 30), "PDR Deep Transform WeightOpt - PR Curves", fill="#111827", font=font(28, True))
    plot = (90, 110, 900, 660)
    draw_axes(draw, plot)
    pr_rows = []
    for legend_idx, panel_name in enumerate(ORDER):
        group = pred[pred["panel"].eq(panel_name)]
        precision, recall, thresholds = precision_recall_curve(group["y_true"], group["y_prob"])
        pr_auc = auc(recall, precision)
        points = [
            (
                int(plot[0] + rec * (plot[2] - plot[0])),
                int(plot[3] - prec * (plot[3] - plot[1])),
            )
            for rec, prec in zip(recall, precision)
        ]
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
    save_to_fig_dirs(image, "pdr_deep_weightopt_pr_curves.png", "11_deep_weightopt_pr_curves.png")
    pd.DataFrame(pr_rows).to_csv(ARTIFACT / "tables" / "pdr_deep_weightopt_pr_curve_points.csv", index=False)

    image = Image.new("RGB", (1200, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 30), "PDR Deep Transform WeightOpt - Threshold Sweep", fill="#111827", font=font(28, True))
    threshold_rows = []
    for box, panel_name in zip(boxes, ORDER):
        group = pred[pred["panel"].eq(panel_name)]
        y_true = group["y_true"].to_numpy(dtype=int)
        y_prob = group["y_prob"].to_numpy(dtype=float)
        thresholds = np.unique(np.quantile(y_prob, np.linspace(0, 1, 101)))
        f1s = []
        for threshold in thresholds:
            yhat = (y_prob >= threshold).astype(int)
            tp = int(((yhat == 1) & (y_true == 1)).sum())
            fp = int(((yhat == 1) & (y_true == 0)).sum())
            fn = int(((yhat == 0) & (y_true == 1)).sum())
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            f1s.append(f1)
            threshold_rows.append({"panel": panel_name, "threshold": float(threshold), "f1": float(f1), "tp": tp, "fp": fp, "fn": fn})
        selected_t = float(panel[panel["panel"].eq(panel_name)].iloc[0]["threshold"])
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
    save_to_fig_dirs(image, "pdr_deep_weightopt_threshold_sweep.png", "12_deep_weightopt_threshold_sweep.png")
    pd.DataFrame(threshold_rows).to_csv(ARTIFACT / "tables" / "pdr_deep_weightopt_threshold_sweep.csv", index=False)


def update_summary(comparison: pd.DataFrame) -> None:
    summary_path = ARTIFACT / "PDR_ARTIFACT_SUMMARY.md"
    summary = summary_path.read_text(encoding="utf-8")
    best = comparison.iloc[0]
    panel = pd.read_csv(DEEP_MCC_RUN / "panel_metrics_all_objectives.csv")
    lofo_summary = pd.read_csv(LOFO_RUN / "summary_holdout_macro.csv").iloc[0]
    lofo_panel = pd.read_csv(LOFO_RUN / "panel_holdout_summary.csv")
    fixed_lofo_f1 = pd.read_csv(FIXED_LOFO_F1_RUN / "fixed_weight_lofo_summary.csv")
    fixed_lofo_mcc = pd.read_csv(FIXED_LOFO_MCC_RUN / "fixed_weight_lofo_summary.csv")
    panel_table = panel[
        [
            "panel",
            "threshold",
            "f1",
            "mcc",
            "accuracy",
            "f1_prior_80",
            "mcc_prior_80",
            "fp",
            "fn",
            "compact_weights_json",
        ]
    ].copy()
    table_text = markdown_table(panel_table)
    lofo_table = markdown_table(
        lofo_panel[
            [
                "panel",
                "f1",
                "mcc",
                "f1_prior_80",
                "mcc_prior_80",
                "specificity",
                "fp",
                "fn",
            ]
        ]
    )
    fixed_lofo_table = markdown_table(
        pd.concat(
            [
                fixed_lofo_f1.assign(threshold_objective="f1"),
                fixed_lofo_mcc.assign(threshold_objective="mcc_prior_80"),
            ],
            ignore_index=True,
        )[
            [
                "threshold_objective",
                "candidate",
                "f1",
                "f1_prior_80",
                "mcc_prior_80",
                "specificity",
                "fp",
                "fn",
            ]
        ]
    )
    best_fixed_f1 = fixed_lofo_f1.iloc[0]
    best_fixed_mcc = fixed_lofo_mcc.iloc[0]
    comparison_text = markdown_table(comparison[
        [
            "candidate",
            "objective",
            "macro_f1",
            "delta_macro_f1_vs_son",
            "delta_macro_f1_vs_best_previous_transform",
            "macro_f1_prior_80",
            "macro_mcc_prior_80",
            "pooled_fp",
            "pooled_fn",
        ]
    ])
    block = f"""## 18.06 Deep Transform WeightOpt Denemesi

36 transform OOF kaynağı üzerinde daha derin NumPy Dirichlet random/local search çalıştırıldı (`samples=50000`, panel başına 55037 aday). En iyi dengeli aday `deep_transform_weightopt_mcc_prior_80` oldu.

### Deep WeightOpt Karşılaştırma

{comparison_text}

Öne çıkan sonuç: macro F1 `{best['macro_f1']:.6f}`, F1@80 `{best['macro_f1_prior_80']:.6f}`, MCC@80 `{best['macro_mcc_prior_80']:.6f}`, pooled FP/FN `{int(best['pooled_fp'])}/{int(best['pooled_fn'])}`.

### Deep WeightOpt Panel İçeriği

{table_text}

Ek dosyalar:

- `tables/pdr_deep_weightopt_comparison_vs_previous.csv`
- `tables/pdr_deep_weightopt_best_balanced_panel_metrics.csv`
- `tables/pdr_deep_weightopt_model_contents.csv`
- `tables/pdr_deep_weightopt_predictions_mccprior.csv`
- `model_params/pdr_deep_weightopt_transforms_mccprior_model_params.json`
- `figures/pdr_deep_weightopt_model_comparison.png`
- `figures/pdr_deep_weightopt_confusion_matrices.png`
- `figures/pdr_deep_weightopt_pr_curves.png`
- `figures/pdr_deep_weightopt_threshold_sweep.png`

### Fold-Dışı Sağlamlık Kontrolü

Aynı optimizasyon leave-one-fold-out kontrolüyle de ölçüldü: ağırlık ve threshold her seferinde kalan foldlarda seçildi, dışarıdaki foldda değerlendirildi. Bu kontrol final OOF skorunu değil, overfit riskini gösterir.

LOFO macro F1 `{float(lofo_summary['f1']):.6f}`, F1@80 `{float(lofo_summary['f1_prior_80']):.6f}`, MCC@80 `{float(lofo_summary['mcc_prior_80']):.6f}`, pooled FP/FN `{int(lofo_summary['fp'])}/{int(lofo_summary['fn'])}`.

{lofo_table}

LOFO dosyaları:

- `tables/pdr_deep_weightopt_lofo_summary_macro.csv`
- `tables/pdr_deep_weightopt_lofo_panel_summary.csv`
- `tables/pdr_deep_weightopt_lofo_fold_metrics.csv`
- `tables/pdr_deep_weightopt_lofo_predictions.csv`

### Sabit Ağırlık LOFO Karşılaştırması

Bu kontrol, her adayın final ağırlıklarını sabit tutup sadece threshold'u train foldlarda yeniden seçer. Hidden/test davranışını okumak için ağırlıkları yeniden optimize eden LOFO'ya göre daha doğrudan bir kıyastır.

Normal F1 threshold objective'inde en iyi sabit-ağırlık LOFO adayı `{best_fixed_f1['candidate']}`: macro F1 `{float(best_fixed_f1['f1']):.6f}`, F1@80 `{float(best_fixed_f1['f1_prior_80']):.6f}`, MCC@80 `{float(best_fixed_f1['mcc_prior_80']):.6f}`, FP/FN `{int(best_fixed_f1['fp'])}/{int(best_fixed_f1['fn'])}`.

MCC@80 threshold objective'inde en iyi sabit-ağırlık LOFO adayı `{best_fixed_mcc['candidate']}`: macro F1 `{float(best_fixed_mcc['f1']):.6f}`, F1@80 `{float(best_fixed_mcc['f1_prior_80']):.6f}`, MCC@80 `{float(best_fixed_mcc['mcc_prior_80']):.6f}`, FP/FN `{int(best_fixed_mcc['fp'])}/{int(best_fixed_mcc['fn'])}`.

{fixed_lofo_table}

Sabit-ağırlık LOFO dosyaları:

- `tables/pdr_fixed_weight_lofo_f1_summary.csv`
- `tables/pdr_fixed_weight_lofo_mcc_summary.csv`
- `tables/pdr_fixed_weight_lofo_f1_panel_summary.csv`
- `tables/pdr_fixed_weight_lofo_mcc_panel_summary.csv`

"""
    marker = "## 18.06 Deep Transform WeightOpt Denemesi"
    if marker in summary:
        start = summary.index(marker)
        next_marker = summary.find("\n## ", start + 1)
        if next_marker == -1:
            summary = summary[:start] + block
        else:
            summary = summary[:start] + block + summary[next_marker + 1 :]
    else:
        insert_at = summary.find("## Paket Tamamlama Kontrolü")
        if insert_at == -1:
            summary = block + summary
        else:
            summary = summary[:insert_at] + block + summary[insert_at:]
    summary_path.write_text(summary, encoding="utf-8")


def update_manifest() -> None:
    manifest_path = ARTIFACT / "pdr_artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["selected_model"] = "deep_transform_weightopt_mcc_prior_80"
    manifest["deep_weightopt_runs"] = {
        "f1": str(DEEP_F1_RUN),
        "mcc_prior_80": str(DEEP_MCC_RUN),
        "f1_prior_80": str(DEEP_F1_PRIOR_RUN),
        "best_balanced_candidate": "deep_transform_weightopt_mcc_prior_80",
        "best_macro_f1": 0.9366312645330824,
        "best_macro_f1_prior_80": 0.9437299454108776,
        "best_macro_mcc_prior_80": 0.695429160125324,
    }
    lofo_summary = pd.read_csv(LOFO_RUN / "summary_holdout_macro.csv").iloc[0]
    fixed_lofo_f1 = pd.read_csv(FIXED_LOFO_F1_RUN / "fixed_weight_lofo_summary.csv").iloc[0]
    fixed_lofo_mcc = pd.read_csv(FIXED_LOFO_MCC_RUN / "fixed_weight_lofo_summary.csv").iloc[0]
    manifest["deep_weightopt_lofo_validation"] = {
        "run_dir": str(LOFO_RUN),
        "macro_f1": float(lofo_summary["f1"]),
        "macro_f1_prior_80": float(lofo_summary["f1_prior_80"]),
        "macro_mcc_prior_80": float(lofo_summary["mcc_prior_80"]),
        "pooled_fp": int(lofo_summary["fp"]),
        "pooled_fn": int(lofo_summary["fn"]),
    }
    manifest["fixed_weight_lofo_validation"] = {
        "f1_threshold_objective_run": str(FIXED_LOFO_F1_RUN),
        "mcc_threshold_objective_run": str(FIXED_LOFO_MCC_RUN),
        "best_fixed_weight_f1_candidate": str(fixed_lofo_f1["candidate"]),
        "best_fixed_weight_f1_macro_f1": float(fixed_lofo_f1["f1"]),
        "best_fixed_weight_f1_macro_f1_prior_80": float(fixed_lofo_f1["f1_prior_80"]),
        "best_fixed_weight_f1_macro_mcc_prior_80": float(fixed_lofo_f1["mcc_prior_80"]),
        "best_fixed_weight_mcc_candidate": str(fixed_lofo_mcc["candidate"]),
        "best_fixed_weight_mcc_macro_f1": float(fixed_lofo_mcc["f1"]),
        "best_fixed_weight_mcc_macro_f1_prior_80": float(fixed_lofo_mcc["f1_prior_80"]),
        "best_fixed_weight_mcc_macro_mcc_prior_80": float(fixed_lofo_mcc["mcc_prior_80"]),
        "recommended_robust_normal_f1_candidate": str(fixed_lofo_f1["candidate"]),
    }
    manifest["generated_files"] = sorted(str(path.relative_to(ARTIFACT)).replace("\\", "/") for path in ARTIFACT.rglob("*") if path.is_file())
    manifest["completion_check"]["deep_weightopt_results"] = True
    manifest["completion_check"]["deep_weightopt_graphs"] = True
    manifest["completion_check"]["deep_weightopt_lofo_validation"] = True
    manifest["completion_check"]["fixed_weight_lofo_validation"] = True
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def markdown_table(df: pd.DataFrame) -> str:
    render = df.copy()
    for col in render.columns:
        if pd.api.types.is_float_dtype(render[col]):
            render[col] = render[col].map(lambda value: f"{value:.6f}")
        else:
            render[col] = render[col].astype(str)
    headers = [str(col) for col in render.columns]
    rows = render.to_numpy(dtype=str).tolist()
    widths = [
        max(len(headers[idx]), *(len(row[idx]) for row in rows)) if rows else len(headers[idx])
        for idx in range(len(headers))
    ]

    def fmt(values: list[str]) -> str:
        return "| " + " | ".join(value.ljust(widths[idx]) for idx, value in enumerate(values)) + " |"

    lines = [fmt(headers), "| " + " | ".join("-" * width for width in widths) + " |"]
    lines.extend(fmt(row) for row in rows)
    return "\n".join(lines)


def main() -> None:
    copy_run_outputs()
    comparison = comparison_rows()
    write_model_contents()
    write_graphs()
    update_summary(comparison)
    update_manifest()
    print(ARTIFACT)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
