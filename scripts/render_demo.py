#!/usr/bin/env python3
"""
Render a 1280x720 product-grade demo video (MP4 + GIF) directly from real
EdgeWafer-AD Colab T4 benchmark results (results/results.json).
"""
import json
import math
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
DEMO_DIR = ROOT / "demo"
DEMO_DIR.mkdir(exist_ok=True)
FRAMES_DIR = Path("/tmp/edgewafer_frames")
FRAMES_DIR.mkdir(exist_ok=True)

W, H = 1280, 720
BG = (11, 15, 23)
CARD = (19, 25, 38)
BORDER = (38, 49, 71)
TEXT = (241, 245, 249)
MUTED = (148, 163, 184)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
ROSE = (251, 113, 133)


def load_font(size, bold=False):
    candidates = [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


F_H1 = load_font(28, bold=True)
F_H2 = load_font(19, bold=True)
F_BODY = load_font(15, bold=False)
F_BOLD = load_font(15, bold=True)
F_SMALL = load_font(13, bold=False)
F_BIG = load_font(30, bold=True)


def heat_color(v):
    # v in [0, 1] -> dark blue -> cyan -> yellow -> red
    v = max(0.0, min(1.0, v))
    if v < 0.33:
        t = v / 0.33
        return (int(15 + 30 * t), int(35 + 160 * t), int(90 + 150 * t))
    elif v < 0.66:
        t = (v - 0.33) / 0.33
        return (int(45 + 210 * t), int(195 + 30 * t), int(240 - 190 * t))
    else:
        t = (v - 0.66) / 0.34
        return (255, int(225 - 165 * t), int(50 - 30 * t))


def render_wafer_bitmap(wafer, gradcam=None, alpha=0.0, size=312):
    # 52x52 -> size x size (6px per die)
    cell = size // 52
    img = Image.new("RGB", (52 * cell, 52 * cell), (13, 18, 28))
    draw = ImageDraw.Draw(img)
    for r in range(52):
        for c in range(52):
            v = wafer[r][c]
            if v == 0:
                continue
            base = (30, 58, 95) if v == 1 else (244, 63, 94)
            if gradcam is not None and alpha > 0:
                gv = gradcam[r][c]
                hc = heat_color(gv)
                blend = alpha * min(1.0, gv * 1.15)
                col = tuple(int(base[i] * (1 - blend) + hc[i] * blend) for i in range(3))
            else:
                col = base
            x0, y0 = c * cell, r * cell
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=col)
    return img


def rounded(draw, box, r=14, fill=CARD, outline=BORDER, width=1):
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def draw_frame(sample_idx, cam_alpha, step_label):
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Top bar
    draw.rectangle([0, 0, W, 68], fill=(15, 20, 32))
    draw.line([(0, 68), (W, 68)], fill=BORDER, width=1)
    draw.text((32, 18), "EdgeWafer-AD", fill=TEXT, font=F_H1)
    draw.text((255, 25), "MixedWM38 (38,015 Wafers)  |  ONNX INT8 Quantization & Unseen Compound OOD Benchmark", fill=MUTED, font=F_BODY)
    rounded(draw, [1045, 18, 1248, 50], r=16, fill=(22, 42, 68), outline=CYAN, width=1)
    draw.text((1065, 26), step_label, fill=CYAN, font=F_SMALL)

    s = DATA["samples"][sample_idx]
    qa = DATA["track_a_quantization"]
    tb = DATA["track_b_ood"]

    # Left card: Wafer + Grad-CAM
    rounded(draw, [32, 88, 636, 688], r=16)
    draw.text((54, 108), f"Wafer: {s['title']}", fill=TEXT, font=F_H2)
    badge_col = ROSE if s["is_ood"] else EMERALD
    badge_bg = (68, 22, 34) if s["is_ood"] else (18, 58, 46)
    badge_txt = "OOD ALERT (Unseen 3+/4-Mix)" if s["is_ood"] else "IN-DISTRIBUTION"
    rounded(draw, [400, 104, 616, 134], r=14, fill=badge_bg, outline=badge_col, width=1)
    draw.text((414, 112), badge_txt, fill=badge_col, font=F_SMALL)

    # Raw wafer + Grad-CAM side-by-side
    raw_bm = render_wafer_bitmap(s["wafer"], None, 0.0, size=260)
    cam_bm = render_wafer_bitmap(s["wafer"], s["gradcam"], cam_alpha, size=260)
    img.paste(raw_bm, (56, 156))
    img.paste(cam_bm, (344, 156))
    draw.rectangle([56, 156, 56 + 260, 156 + 260], outline=BORDER, width=1)
    draw.rectangle([344, 156, 344 + 260, 156 + 260], outline=CYAN if cam_alpha > 0.2 else BORDER, width=2)
    draw.text((56, 424), "Raw 52x52 Wafer Map (Pass / Fail Die)", fill=MUTED, font=F_SMALL)
    draw.text((344, 424), f"ResNet-18 Grad-CAM Overlay ({int(cam_alpha*100)}%)", fill=CYAN, font=F_SMALL)

    # Ground Truth vs Prediction + Per-class probabilities
    true_str = " + ".join(s["true_labels"])
    pred_str = " + ".join(s["pred_labels"])
    draw.text((56, 456), f"Ground Truth: {true_str}", fill=TEXT, font=F_BOLD)
    draw.text((56, 480), f"Predicted:    {pred_str}", fill=EMERALD if not s["is_ood"] else AMBER, font=F_BOLD)
    mult = sum(s["probs"].values())
    draw.text((390, 456), f"Expected Multiplicity: {mult:.2f}", fill=ROSE if mult > 2.15 else CYAN, font=F_BOLD)
    draw.text((390, 480), "OOD Threshold: > 2.15 defects", fill=MUTED, font=F_SMALL)

    # 8-head probability bars (2 columns x 4 rows)
    probs_items = list(s["probs"].items())
    for i, (k, p) in enumerate(probs_items):
        col_i = i // 4
        row_i = i % 4
        bx = 56 + col_i * 284
        by = 520 + row_i * 38
        draw.text((bx, by), f"{k}", fill=TEXT if p >= 0.5 else MUTED, font=F_SMALL)
        draw.text((bx + 210, by), f"{p*100:5.1f}%", fill=TEXT if p >= 0.5 else MUTED, font=F_SMALL)
        draw.rounded_rectangle([bx, by + 18, bx + 256, by + 26], radius=4, fill=(30, 41, 59))
        bar_w = max(2, int(256 * p))
        bar_col = ROSE if (s["is_ood"] and p >= 0.5) else (CYAN if p >= 0.5 else (71, 85, 105))
        draw.rounded_rectangle([bx, by + 18, bx + bar_w, by + 26], radius=4, fill=bar_col)

    # Right Top Card: Track A ONNX Quantization Benchmark
    rounded(draw, [656, 88, 1248, 376], r=16)
    draw.text((678, 108), "Track A  -  Edge ONNX Runtime Quantization (CPU)", fill=TEXT, font=F_H2)
    draw.text((678, 134), "ResNet-18 (11.2M params)  |  3.75x Speedup & -74.9% Size with Zero F1 Drop", fill=EMERALD, font=F_SMALL)

    rows = [
        ("FP32 Baseline", qa["fp32"]["size_mb"], qa["fp32"]["latency_ms"], qa["fp32"]["throughput_wps"], qa["fp32"]["macro_f1"], MUTED),
        ("Mixed-Prec INT8", qa["mixed_precision_int8"]["size_mb"], qa["mixed_precision_int8"]["latency_ms"], qa["mixed_precision_int8"]["throughput_wps"], qa["mixed_precision_int8"]["calibrated_macro_f1"], CYAN),
        ("Static INT8 + Cal", qa["static_int8"]["size_mb"], qa["static_int8"]["latency_ms"], qa["static_int8"]["throughput_wps"], qa["static_int8"]["calibrated_macro_f1"], EMERALD),
    ]
    max_wps = max(r[3] for r in rows)
    for idx, (label, sz, lat, wps, f1, col) in enumerate(rows):
        y = 172 + idx * 62
        draw.text((678, y), label, fill=TEXT, font=F_BOLD)
        draw.text((835, y), f"{sz:5.2f} MB  |  {lat:.2f} ms  |  {wps:5.1f} wafers/s  |  F1 {f1:.4f}", fill=col, font=F_SMALL)
        draw.rounded_rectangle([678, y + 24, 1222, y + 40], radius=6, fill=(30, 41, 59))
        bw = int(544 * (wps / max_wps))
        draw.rounded_rectangle([678, y + 24, 678 + bw, y + 40], radius=6, fill=col)

    # Right Bottom Card: Track B Unseen OOD Detection
    rounded(draw, [656, 396, 1248, 688], r=16)
    draw.text((678, 416), "Track B  -  Unseen 3+/4-Mix Compound OOD Detection", fill=TEXT, font=F_H2)
    draw.text((678, 442), f"17,000 Unseen OOD Wafers  |  Temp Scaling T={tb['temperature']} (ECE {tb['ece_raw']:.5f} -> {tb['ece_calibrated']:.5f})", fill=CYAN, font=F_SMALL)

    m = tb["methods"]
    ood_rows = [
        ("Joint Energy (Naive)", m["Joint Energy Score"]["auroc"], m["Joint Energy Score"]["fpr95"], (100, 116, 139)),
        ("Max-Prob MSP (1-max p)", m["Naive MSP (1 - max p)"]["auroc"], m["Naive MSP (1 - max p)"]["fpr95"], AMBER),
        ("Binary Entropy Sum", m["Binary Entropy Sum"]["auroc"], m["Binary Entropy Sum"]["fpr95"], CYAN),
        ("Expected Multiplicity", m["Expected Defect Multiplicity"]["auroc"], m["Expected Defect Multiplicity"]["fpr95"], EMERALD),
    ]
    for idx, (label, auroc, fpr, col) in enumerate(ood_rows):
        y = 478 + idx * 48
        draw.text((678, y), label, fill=TEXT, font=F_BOLD if idx == 3 else F_SMALL)
        draw.text((905, y), f"AUROC {auroc:.4f}   |   FPR@95TPR {fpr*100:5.1f}%", fill=col, font=F_BOLD if idx == 3 else F_SMALL)
        draw.rounded_rectangle([678, y + 22, 1222, y + 32], radius=5, fill=(30, 41, 59))
        bw = int(544 * auroc)
        draw.rounded_rectangle([678, y + 22, 678 + bw, y + 32], radius=5, fill=col)

    return img


def main():
    for f in FRAMES_DIR.glob("*.png"):
        f.unlink()

    # Showcase 6 key samples: Donut, Edge-Ring, Scratch, 2-Mix, Unseen 3-Mix (OOD), Unseen 4-Mix (OOD)
    order = [2, 3, 4, 5, 6, 7]
    fps = 12
    frame_idx = 0
    for step_num, s_idx in enumerate(order, start=1):
        label = f"SAMPLE {step_num} / {len(order)}"
        # 2.0s per sample = 24 frames: fade Grad-CAM in smoothly
        for f in range(24):
            alpha = min(0.85, max(0.0, (f - 3) / 10.0 * 0.85))
            im = draw_frame(s_idx, alpha, label)
            im.save(FRAMES_DIR / f"f_{frame_idx:04d}.png")
            frame_idx += 1

    mp4_path = DEMO_DIR / "edgewafer-demo.mp4"
    gif_path = DEMO_DIR / "edgewafer-demo.gif"

    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error",
        "-framerate", str(fps),
        "-i", str(FRAMES_DIR / "f_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
        str(mp4_path),
    ])
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(mp4_path),
        "-vf", "fps=8,scale=840:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
        str(gif_path),
    ])
    print(f"Rendered {mp4_path} ({mp4_path.stat().st_size // 1024} KB) and {gif_path} ({gif_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
