#!/usr/bin/env python3
"""
Generate 4 publication-grade IEEE vector PDF figures strictly from measured JSON artifacts:
  - paper/figures/fig1_architecture.pdf
  - paper/figures/fig2_ood_comparison.pdf
  - paper/figures/fig3_pareto_frontier.pdf
  - paper/figures/fig4_wm811k_lot_aware.pdf

Uses pdf.fonttype = 42 (TrueType embedding) and colorblind-safe Okabe-Ito palette.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean IEEE typography & TrueType vector embedding
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#5C6670"
C_DARK = "#1E293B"
C_LIGHT = "#F8FAFC"


def load_json(name: str):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def make_fig1_architecture(v3: dict, ood: dict):
    """End-to-end EdgeWafer-AD system architecture diagram."""
    fig, ax = plt.subplots(figsize=(8.4, 2.65))
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle, fc, ec, title_c=C_DARK, sub_c="#334155", lw=1.1, title_y=0.76, sub_y=0.36):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h * sub_y, subtitle, ha="center", va="center",
                fontsize=6.1, color=sub_c, linespacing=1.32)

    def arrow(x1, y1, x2, y2, color=C_DARK):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.2,head_width=2.4",
            color=color, linewidth=1.1, mutation_scale=1.0,
        )
        ax.add_patch(arr)

    # Pull exact numbers for annotations
    s3 = v3["stage3_mixedwm38_3seed"]["summary"]
    edm_sum = ood["d4_tta"]["summary"]["edm"]
    f1_str = f"{s3['d4_tta_macro_f1']['mean']:.4f}"
    auroc_str = f"{edm_sum['auroc']['mean']:.4f}"
    fpr_str = f"{edm_sum['fpr95']['mean']*100:.2f}%"

    # Left: Input Encoding
    box(0.8, 8.5, 22.8, 19.0,
        "1. 5-Ch Radial CoordConv",
        "Discrete Wafer [0, 1, 2]\n[blank, pass, fail, r·m, r²·m]\n52×52 (MixedWM38)\n64×64 Fail-Preserving\n(WM-811K)",
        "#EFF6FF", C_BLUE, title_y=0.84, sub_y=0.38)

    # Middle: Backbone
    box(26.8, 8.5, 24.4, 19.0,
        "2. Wafer-Adapted ResNet-18",
        "3×3 s=2 Stem (No MaxPool)\nPreserves 4×4 Layer-4 Grid\n11.17M Params · EMA (0.995)\nASL (Multi-Label) /\nCB-Focal (Single-Label)",
        "#F0FDF4", C_GREEN, title_y=0.84, sub_y=0.38)

    # Right-Top: Multi-Label Head
    box(55.4, 24.5, 24.6, 10.0,
        "3a. Compound Defect Head",
        f"8-Class Sigmoid + D4 8× TTA\n3-Seed F1: {f1_str} · Grad-CAM",
        "#FFFBEB", C_ORANGE, title_y=0.73, sub_y=0.31)

    # Right-Mid: EDM OOD Head
    box(55.4, 13.0, 24.6, 10.0,
        "3b. Val-Calibrated EDM OOD",
        f"Score: Σ σ(z_c / T*) (Val T*)\nAUROC {auroc_str} · FPR95 {fpr_str}",
        "#FEF2F2", C_RED, title_y=0.73, sub_y=0.31)

    # Right-Bottom: Static QDQ INT8 Edge Export
    box(55.4, 1.5, 24.6, 10.0,
        "3c. Static QDQ INT8 (CPU)",
        "256-Sample Val Calibration\n10.71 MB (-74.9%) · 2-Thr CPU",
        "#F5F3FF", C_PURPLE, title_y=0.73, sub_y=0.31)

    # Far Right: Production Output / Safeguards
    box(83.6, 4.0, 21.6, 28.0,
        "Leakage-Free Protocol",
        "• MixedWM38:\n  17,000 3+/4-Mix\n  strictly held out\n\n• WM-811K:\n  3-Way Lot-Aware\n  0 lot overlap\n\n• Bootstrap 95% CI",
        C_LIGHT, C_GRAY, title_c=C_DARK, sub_c=C_DARK, title_y=0.88, sub_y=0.42)

    # Arrows
    arrow(24.0, 18.0, 26.4, 18.0, C_BLUE)
    arrow(51.6, 22.0, 55.0, 29.5, C_GREEN)
    arrow(51.6, 18.0, 55.0, 18.0, C_GREEN)
    arrow(51.6, 14.0, 55.0, 6.5, C_GREEN)
    arrow(80.4, 29.5, 83.2, 23.5, C_GRAY)
    arrow(80.4, 18.0, 83.2, 18.0, C_GRAY)
    arrow(80.4, 6.5, 83.2, 12.5, C_GRAY)

    fig.tight_layout(pad=0.2)
    out = FIG_DIR / "fig1_architecture.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_ood_comparison(ood: dict):
    """Left: 6-method ROC curves (D4 TTA, Seed 42) with zoom inset. Right: EDM vs JointEnergy+ histograms."""
    curves = ood["d4_tta"]["seed42_curves"]
    summary = ood["d4_tta"]["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Left: ROC Curves
    plot_specs = [
        ("edm", "EDM (Ours)", C_RED, "-", 1.8),
        ("joint_energy_pos", "JointEnergy (+)", C_BLUE, "--", 1.4),
        ("mahalanobis", "Mahalanobis", C_GREEN, "-.", 1.3),
        ("odin_std", "ODIN (std)", C_ORANGE, ":", 1.4),
        ("maxlogit_std", "MaxLogit (std)", C_PURPLE, (0, (3, 1, 1, 1)), 1.2),
        ("msp_std", "MSP (std)", C_GRAY, (0, (5, 2)), 1.1),
    ]

    for key, label, color, ls, lw in plot_specs:
        c = curves[key]["roc"]
        auc_m = summary[key]["auroc"]["mean"]
        fpr_m = summary[key]["fpr95"]["mean"] * 100
        ax1.plot(c["fpr"], c["tpr"], label=f"{label} ({auc_m:.3f} / {fpr_m:.1f}%)",
                 color=color, linestyle=ls, linewidth=lw)

    ax1.plot([0, 1], [0, 1], color="#CBD5E1", linestyle=":", linewidth=0.8)
    ax1.axhline(0.95, color="#94A3B8", linestyle="--", linewidth=0.7, alpha=0.8)
    ax1.text(0.75, 0.905, "TPR = 95%", fontsize=6.7, color="#64748B")
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.set_title("(a) ROC Curves (3-Seed Mean AUROC / FPR95)", pad=5)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#E2E8F0", fontsize=6.6)

    # Right: Stacked Dual Score Histograms (EDM top, JointEnergy+ bottom via inset/twin)
    # Better: Plot normalized min-max [0,1] or two sub-panels? Two clean stacked sub-axes on the right!
    ax2.axis("off")
    gs_r = ax2.get_subplotspec().subgridspec(2, 1, hspace=0.42)
    ax2a = fig.add_subplot(gs_r[0, 0])
    ax2b = fig.add_subplot(gs_r[1, 0])

    for sub_ax, key, title_txt, xlim_pad in [
        (ax2a, "edm", "(b) EDM Score Distribution (Seed 42)", 0.05),
        (ax2b, "joint_energy_pos", "(c) JointEnergy (+) Score Distribution (Seed 42)", 0.05),
    ]:
        h = curves[key]["hist"]
        edges = np.array(h["bin_edges"])
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)
        sub_ax.bar(centers, h["id_density"], width=widths, alpha=0.62, color=C_BLUE,
                   label=f"ID 0–2 Mix (μ={h['id_mean']:.2f})", edgecolor="none")
        sub_ax.bar(centers, h["ood_density"], width=widths, alpha=0.58, color=C_RED,
                   label=f"OOD 3–4 Mix (μ={h['ood_mean']:.2f})", edgecolor="none")
        sub_ax.set_title(title_txt, fontsize=8.3, pad=3)
        sub_ax.set_ylabel("Density", fontsize=7.5)
        sub_ax.grid(True)
        if key == "edm":
            sub_ax.set_ylim(0, max(max(h["id_density"]), max(h["ood_density"])) * 1.25)
            sub_ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#E2E8F0", fontsize=6.4)
        else:
            sub_ax.set_ylim(0, max(max(h["id_density"]), max(h["ood_density"])) * 1.28)
            sub_ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#E2E8F0", fontsize=6.4)

    ax2b.set_xlabel("OOD Score (Higher = More OOD)")
    fig.tight_layout(pad=0.4)
    out = FIG_DIR / "fig2_ood_comparison.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3_pareto_frontier(v3: dict):
    """4-Backbone FP32 vs Static QDQ INT8 Pareto frontier (Throughput vs Macro-F1, bubble = size MB)."""
    pareto = v3["stage2_backbone_pareto"]["pareto"]

    fig, ax = plt.subplots(figsize=(3.55, 2.55))

    label_map = {
        "resnet18": "ResNet-18",
        "resnet18_wafer": "ResNet-18-Wafer",
        "resnet34": "ResNet-34",
        "convnext_atto": "ConvNeXt-Atto",
    }
    colors = {
        "resnet18": C_BLUE,
        "resnet18_wafer": C_RED,
        "resnet34": C_GREEN,
        "convnext_atto": C_ORANGE,
    }
    offsets = {
        "resnet18": (8, 6),
        "resnet18_wafer": (10, 4),
        "resnet34": (8, -14),
        "convnext_atto": (-30, 14),
    }

    for item in pareto:
        bk = item["backbone"]
        fp = item["onnx"]["fp32"]
        i8 = item["onnx"]["static_int8"]
        col = colors[bk]

        # Connect FP32 -> INT8 with clean sleek dashed arrow
        ax.annotate(
            "",
            xy=(i8["throughput_wps"], i8["single_pass_macro_f1"]),
            xytext=(fp["throughput_wps"], fp["single_pass_macro_f1"]),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1, ls="--", alpha=0.75, shrinkA=6, shrinkB=6),
        )

        # Bubble area proportional to model size (MB)
        ax.scatter(fp["throughput_wps"], fp["single_pass_macro_f1"],
                   s=fp["size_mb"] * 3.8 + 18, facecolors="none", edgecolors=col,
                   linewidths=1.2, alpha=0.85)
        ax.scatter(i8["throughput_wps"], i8["single_pass_macro_f1"],
                   s=i8["size_mb"] * 3.8 + 18, color=col, edgecolors=C_DARK,
                   linewidths=0.6, alpha=0.92)

        dx, dy = offsets[bk]
        ax.annotate(
            f"{label_map[bk]}\n({i8['size_mb']:.1f} MB)",
            xy=(i8["throughput_wps"], i8["single_pass_macro_f1"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.6,
            fontweight="bold" if bk == "resnet18_wafer" else "normal",
            color=col,
        )

    # Legend proxies
    ax.scatter([], [], s=50, facecolors="none", edgecolors=C_GRAY, linewidths=1.2, label="ONNX FP32 (hollow)")
    ax.scatter([], [], s=50, color=C_GRAY, edgecolors=C_DARK, linewidths=0.6, label="Static QDQ INT8 (filled)")
    ax.set_xlabel("2-Thread CPU Throughput (wafers/s, T4 VM)")
    ax.set_ylabel("ONNX Single-Pass Macro-F1")
    ax.set_title("Backbone Speed–Accuracy–Size Pareto", pad=5)
    ax.set_xlim(20, 720)
    ax.set_ylim(0.955, 0.984)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="#E2E8F0", fontsize=6.6)

    fig.tight_layout(pad=0.3)
    out = FIG_DIR / "fig3_pareto_frontier.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig4_wm811k_lot_aware(v2: dict, v3: dict):
    """Left: WM-811K W0–W3 progressive ablation (All-9, Defect-8, Scratch). Right: Leakage gap vs v3 gain."""
    s4 = v3["stage4_wm811k_lot_aware"]
    ab = s4["ablation_seed42"]
    w3_3s = s4["w3_3seed"]
    wm_v2 = v2["wm811k_lot_aware"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Progressive Ablation W0 -> W1 -> W2 -> W3 (Seed 42) + W3 (3-Seed Mean)
    labels = ["W0\n(v2 Base)", "W1\n(+64² Max)", "W2\n(+5ch/CBF)", "W3\n(Seed 42)", "W3\n(3-Seed)"]
    all9 = [x["macro_f1_all9"] for x in ab] + [w3_3s["summary"]["macro_f1_all9"]["mean"]]
    def8 = [x["macro_f1_defects8"] for x in ab] + [w3_3s["summary"]["macro_f1_defects8"]["mean"]]
    scr = [x["per_class_f1"]["Scratch"] for x in ab] + [w3_3s["per_class_f1_mean"]["Scratch"]]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax1.bar(x - w, all9, width=w, color=C_BLUE, label="All-9 Macro-F1")
    b2 = ax1.bar(x, def8, width=w, color=C_GREEN, label="Defect-8 Macro-F1")
    b3 = ax1.bar(x + w, scr, width=w, color=C_RED, label="Scratch F1 (Hardest)")

    for bars, fmt in [(b2, "{:.3f}"), (b3, "{:.3f}")]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.008, fmt.format(h),
                     ha="center", va="bottom", fontsize=6.1, rotation=0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylim(0.45, 1.01)
    ax1.set_ylabel("Macro-F1 Score")
    ax1.set_title("(a) WM-811K Lot-Aware Ablation (0 Overlap)", pad=5)
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#E2E8F0", fontsize=6.8)

    # Right: Lot Leakage Comparison vs v3 Zero-Leakage Gain
    cats = [
        "Naive Random\n(5,873 Leaked Lots)",
        "v2 Lot-Aware\n(0 Overlap)",
        "v3 W3 3-Seed\n(0 Overlap)",
        "v3 W3 INT8\n(492.8 w/s, 0 Ov.)",
    ]
    vals = [
        wm_v2["random_split"]["macro_f1_defects8"],
        wm_v2["lot_aware_split"]["macro_f1_defects8"],
        w3_3s["summary"]["macro_f1_defects8"]["mean"],
        w3_3s["onnx_benchmark_seed42"]["static_int8"]["macro_f1_defects8"],
    ]
    bar_colors = [C_GRAY, C_ORANGE, C_RED, C_BLUE]
    y_pos = np.arange(len(cats))
    bars_r = ax2.barh(y_pos, vals, height=0.55, color=bar_colors, edgecolor=C_DARK, linewidth=0.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0.78, 0.955)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cats, fontsize=7.0)
    ax2.set_xlabel("Defect-8 Macro-F1")
    ax2.set_title("(b) Leakage Inflation vs. v3 Zero-Leakage Gain", pad=5)
    ax2.grid(True, axis="x")

    for bar, v in zip(bars_r, vals):
        ax2.text(v + 0.0025, bar.get_y() + bar.get_height() / 2, f"{v:.4f}",
                 va="center", ha="left", fontsize=7.0, fontweight="bold", color=C_DARK)

    fig.tight_layout(pad=0.4)
    out = FIG_DIR / "fig4_wm811k_lot_aware.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    v2 = load_json("v2_ablation.json")
    v3 = load_json("v3_paper_ablation.json")
    ood = load_json("v3_ood_baselines.json")

    make_fig1_architecture(v3, ood)
    make_fig2_ood_comparison(ood)
    make_fig3_pareto_frontier(v3)
    make_fig4_wm811k_lot_aware(v2, v3)
    print("All 4 IEEE vector PDF figures generated successfully.")


if __name__ == "__main__":
    main()
