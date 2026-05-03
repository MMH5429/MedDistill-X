"""Compose the deliverable PDF report from results/."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image as RLImage, PageBreak, Paragraph,
                                 SimpleDocTemplate, Spacer, Table, TableStyle)


def _read_metrics(metrics_csv: Path) -> dict[str, dict[str, dict]]:
    """Returns {subset: {model: {auc, acc, train_time_min}}}."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    with open(metrics_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["subset"]][row["model"]] = {
                "auc": float(row["auc"]) if row["auc"] not in ("", "nan") else float("nan"),
                "acc": float(row["acc"]) if row["acc"] not in ("", "nan") else float("nan"),
                "train_time_min": row.get("train_time_min", ""),
            }
    return out


def _plot_curves(subset: str, log_dir: Path, out_png: Path) -> Path | None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    plotted = False
    for mode, color in [("baseline", "#1f77b4"), ("distill", "#d62728")]:
        history_path = log_dir / f"{mode}_history.json"
        if not history_path.exists():
            continue
        h = json.loads(history_path.read_text(encoding="utf-8"))["history"]
        epochs = list(range(1, len(h["train_loss"]) + 1))
        axes[0].plot(epochs, h["train_loss"], label=mode, color=color, linewidth=2)
        axes[1].plot(epochs, h["val_auc"], label=mode, color=color, linewidth=2)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    axes[0].set_title(f"{subset} — train loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend()
    axes[1].set_title(f"{subset} — val AUC")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("AUC"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_png


def build_report(cfg: dict) -> Path:
    results_dir = cfg["paths"]["results"]
    metrics_csv = results_dir / "metrics.csv"
    out_pdf = results_dir / "report.pdf"

    metrics = _read_metrics(metrics_csv)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("title", parent=styles["Title"], alignment=TA_CENTER,
                                  fontSize=20, spaceAfter=18)
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=8)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, alignment=TA_LEFT,
                            leading=14)

    doc = SimpleDocTemplate(str(out_pdf), pagesize=A4,
                             leftMargin=2 * cm, rightMargin=2 * cm,
                             topMargin=2 * cm, bottomMargin=2 * cm,
                             title="MedAlmighty Mini — demo report")
    flow = []

    # Title page
    flow.append(Paragraph("MedAlmighty Mini", title_style))
    flow.append(Paragraph(
        "Demo: vanilla Hinton knowledge distillation from DINOv2-ViT-S/14 to ResNet-50 "
        "across 12 2D MedMNIST v2 subsets. Built on Ren et al., Frontiers in AI 2025 "
        "(DOI: 10.3389/frai.2025.1527980).", body))
    flow.append(Spacer(1, 14))
    flow.append(Paragraph(
        "Three trained models per subset: <b>baseline</b> (ResNet-50 from scratch), "
        "<b>teacher_probe</b> (DINOv2 features + linear head), <b>distill</b> "
        "(ResNet-50 trained with Hinton KD against teacher soft labels).", body))
    flow.append(Spacer(1, 14))
    flow.append(Paragraph(
        f"Hyperparameters: epochs={cfg['epochs']}, T={cfg['distill_temperature']}, "
        f"alpha={cfg['distill_alpha']}, lr={cfg['lr']}, image_size={cfg['image_size']}.",
        body))
    flow.append(Spacer(1, 18))

    # Summary table
    flow.append(Paragraph("Summary — test AUC and Accuracy by subset", h1))
    summary_rows = [["Subset", "Baseline AUC", "Distill AUC", "Δ AUC",
                      "Baseline Acc", "Distill Acc", "Δ Acc"]]
    deltas = []
    for subset in cfg["subsets"]:
        m = metrics.get(subset, {})
        b = m.get("baseline", {"auc": float("nan"), "acc": float("nan")})
        d = m.get("distill", {"auc": float("nan"), "acc": float("nan")})
        d_auc = d["auc"] - b["auc"]
        d_acc = d["acc"] - b["acc"]
        deltas.append((d_auc, d_acc))
        summary_rows.append([subset,
                              f"{b['auc']:.3f}", f"{d['auc']:.3f}", f"{d_auc:+.3f}",
                              f"{b['acc']:.3f}", f"{d['acc']:.3f}", f"{d_acc:+.3f}"])
    tbl = Table(summary_rows, hAlign="LEFT", colWidths=[3.4 * cm] + [2.3 * cm] * 6)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3d6d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
    ]))
    flow.append(tbl)
    flow.append(PageBreak())

    # Per-subset section
    for subset in cfg["subsets"]:
        flow.append(Paragraph(f"{subset}", h1))

        m = metrics.get(subset, {})
        rows = [["Model", "AUC", "Accuracy", "Train time (min)"]]
        for mk in ("baseline", "teacher_probe", "distill"):
            d = m.get(mk, {})
            tt = d.get("train_time_min", "")
            try:
                tt = f"{float(tt):.1f}"
            except Exception:
                tt = "—"
            rows.append([mk,
                          f"{d.get('auc', float('nan')):.4f}",
                          f"{d.get('acc', float('nan')):.4f}",
                          tt])
        t = Table(rows, hAlign="LEFT", colWidths=[4 * cm, 3 * cm, 3 * cm, 3 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3d6d")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ]))
        flow.append(t)
        flow.append(Spacer(1, 8))

        # Loss/AUC curves
        log_dir = cfg["paths"]["logs"] / subset
        curve_path = cfg["paths"]["results"] / "curves" / f"{subset}.png"
        c = _plot_curves(subset, log_dir, curve_path)
        if c is not None and c.exists():
            flow.append(RLImage(str(c), width=15 * cm, height=6.5 * cm))
            flow.append(Spacer(1, 8))

        # Grad-CAM gallery
        gradcam_dir = cfg["paths"]["results"] / "gradcam"
        gc_files = sorted(gradcam_dir.glob(f"{subset}_*.png"))[:3]
        if gc_files:
            row = []
            for gf in gc_files:
                row.append(RLImage(str(gf), width=4.5 * cm, height=4.5 * cm))
            gc_table = Table([row], hAlign="LEFT")
            gc_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
            flow.append(Paragraph("<b>Grad-CAM++ overlays (distilled student)</b>", body))
            flow.append(Spacer(1, 4))
            flow.append(gc_table)
        flow.append(PageBreak())

    doc.build(flow)
    return out_pdf
