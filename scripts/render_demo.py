#!/usr/bin/env python3
"""
EdgeWafer-AD — Cinematic 27s Cinetic Launch Film Builder & Renderer.

1. Reads real measured data from results/results.json and results/v2_ablation.json.
2. Generates standalone 60fps interactive player at docs/launch.html with deterministic
   window.renderFrame(frameIdx, totalFrames) API.
3. Renders 810 frames (1280x720 @ 30fps, 27.0s) via headless Chrome CDP, synthesizes
   48 kHz stereo procedural Foley audio, normalizes loudness (I=-14 LUFS, TP<-1.0 dBTP),
   and encodes demo/edgewafer-demo.mp4 + 17.5s highlight demo/edgewafer-demo.gif (<= 2.8 MB).
"""
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "results.json"
V2_PATH = ROOT / "results" / "v2_ablation.json"
V3_PATH = ROOT / "results" / "v3_paper_ablation.json"
LAUNCH_HTML = ROOT / "docs" / "launch.html"
DEMO_DIR = ROOT / "demo"
DEMO_DIR.mkdir(exist_ok=True)

FPS = 30
DURATION = 27.0
TOTAL_FRAMES = int(FPS * DURATION)  # 810
GIF_DURATION = 17.5
GIF_MAX_BYTES = int(2.8 * 1024 * 1024)  # 2.8 MB

KEYFRAMES = [
    (42, "/tmp/edgewafer_kf_01_1.4s.png"),
    (102, "/tmp/edgewafer_kf_02_3.4s.png"),
    (264, "/tmp/edgewafer_kf_03_8.8s.png"),
    (435, "/tmp/edgewafer_kf_04_14.5s.png"),
    (600, "/tmp/edgewafer_kf_05_20.0s.png"),
    (714, "/tmp/edgewafer_kf_05b_23.8s.png"),
    (780, "/tmp/edgewafer_kf_06_26.0s.png"),
]


def load_payload():
    r = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    v2 = json.loads(V2_PATH.read_text(encoding="utf-8"))
    v3 = json.loads(V3_PATH.read_text(encoding="utf-8"))

    # Keep only the 4 showcased real samples [2, 5, 6, 7] to keep launch.html compact & fast.
    # Strictly preserve real cam_max; never fabricate Grad-CAM for cam_max == 0 samples.
    pick_indices = [2, 5, 6, 7]
    samples = {}
    for idx in pick_indices:
        s = r["samples"][idx]
        cam = s["gradcam"]
        cam_max = max(max(row) for row in cam) if cam else 0.0
        mult = round(sum(s["probs"].values()), 2)
        samples[str(idx)] = {
            "index": idx,
            "title": s["title"],
            "is_ood": bool(s["is_ood"]),
            "true_labels": s["true_labels"],
            "pred_labels": s["pred_labels"],
            "probs": {k: round(v, 4) for k, v in s["probs"].items()},
            "multiplicity": mult,
            "cam_max": round(cam_max, 4),
            "wafer": s["wafer"],
            "gradcam": cam if cam_max > 0 else None,
        }

    qa = r["track_a_quantization"]
    tb = r["track_b_ood"]
    msp = tb["methods"]["Naive MSP (1 - max p)"]
    s3 = v3["stage3_mixedwm38_3seed"]["summary"]
    s4 = v3["stage4_wm811k_lot_aware"]
    w3 = s4["w3_3seed"]
    w3_onnx = w3["onnx_benchmark_seed42"]
    v3_auroc = s3["ood_auroc"]["mean"]
    v3_fpr95 = s3["ood_fpr95"]["mean"]
    fpr_drop_pts = round((msp["fpr95"] - v3_fpr95) * 100.0, 1)

    return {
        "dataset": {
            "total_samples": r["dataset"]["total_samples"],
            "ood_unseen": r["dataset"]["ood_unseen_3_4_mix"],
        },
        "track_a": {
            "fp32": {
                "size_mb": w3_onnx["fp32"]["size_mb"],
                "latency_ms": w3_onnx["fp32"]["latency_ms"],
                "throughput_wps": w3_onnx["fp32"]["throughput_wps"],
                "macro_f1": s3["d4_tta_macro_f1"]["mean"],
            },
            "static_int8": {
                "size_mb": w3_onnx["static_int8"]["size_mb"],
                "latency_ms": w3_onnx["static_int8"]["latency_ms"],
                "throughput_wps": w3_onnx["static_int8"]["throughput_wps"],
                "calibrated_macro_f1": s3["int8_macro_f1"]["mean"],
            },
            "speedup": w3_onnx["speedup"],
            "size_drop_pct": w3_onnx["size_reduction_pct"],
        },
        "track_b": {
            "msp_auroc": msp["auroc"],
            "msp_fpr95_pct": round(msp["fpr95"] * 100.0),
            "mult_auroc": v3_auroc,
            "mult_fpr95_pct": round(v3_fpr95 * 100.0, 2),
            "fpr_drop_pts": fpr_drop_pts,
            "threshold": 2.15,
        },
        "v3": {
            "three_seed_f1": s3["d4_tta_macro_f1"]["mean"],
            "wm811k_defect8_f1": w3["summary"]["macro_f1_defects8"]["mean"],
            "lot_overlap_aware": s4["lot_overlap_train_test"],
        },
        "samples": samples,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>EdgeWafer-AD — 27s Cinetic Launch Film (60 fps)</title>
<style>
  :root {
    --bg: #04070d;
    --panel: #0a101b;
    --border: #1a2940;
    --ink: #f1f6fc;
    --muted: #8ea4be;
    --cyan: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", sans-serif;
    background: var(--bg);
    color: var(--ink);
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 16px;
  }
  .shell { width: 100%; max-width: 1040px; }
  .stage-wrap {
    width: 100%;
    aspect-ratio: 16 / 9;
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid var(--border);
    box-shadow: 0 28px 72px rgba(0, 0, 0, 0.72);
    background: #04070d;
  }
  canvas { width: 100%; height: 100%; display: block; }
  .controls {
    margin-top: 12px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  button {
    background: var(--cyan);
    color: #04101c;
    border: none;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12.5px;
    font-weight: 700;
    cursor: pointer;
  }
  button.sec {
    background: #101929;
    color: #d7e5f5;
    border: 1px solid var(--border);
    font-weight: 600;
  }
  button.sec:hover { border-color: var(--cyan); color: #fff; }
  input[type="range"] { flex: 1; min-width: 140px; accent-color: var(--cyan); }
  .time {
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    color: var(--muted);
    min-width: 92px;
    text-align: right;
  }
  .beats { display: flex; gap: 6px; flex-wrap: wrap; }
</style>
</head>
<body>
<div class="shell">
  <div class="stage-wrap">
    <canvas id="cv" width="1280" height="720"></canvas>
  </div>
  <div class="controls">
    <button id="btnPlay">Pause</button>
    <button id="btnReplay" class="sec">Replay</button>
    <input id="scrub" type="range" min="0" max="1620" value="0" />
    <span class="time" id="timeLbl">0.00s / 27.0s</span>
    <div class="beats">
      <button class="sec beat" data-s="0">1. Hook</button>
      <button class="sec beat" data-s="4.5">2. OOD</button>
      <button class="sec beat" data-s="11.5">3. Speed</button>
      <button class="sec beat" data-s="17.5">4. Inspector</button>
      <button class="sec beat" data-s="21.5">5. Proof</button>
      <button class="sec beat" data-s="25.0">6. Mark</button>
    </div>
  </div>
</div>

<script>
window.EDGEWAFER_DATA = __DATA_JSON__;

const DATA = window.EDGEWAFER_DATA;
const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const W = 1280, H = 720, DURATION = 27.0;

const C = {
  bg: "#04070d",
  panel: "#0b121f",
  panelSoft: "#0e1726",
  border: "#1d2d45",
  text: "#f1f6fc",
  muted: "#8ea4be",
  dim: "#52657d",
  passDie: "#10243e",
  failDie: "#ff3366",
  cyan: "#38bdf8",
  emerald: "#34d399",
  rose: "#fb7185",
  amber: "#fbbf24",
  font: '-apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Helvetica Neue", sans-serif',
  mono: 'ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace',
};

const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const map = (v, a, b) => clamp((v - a) / (b - a));
const lerp = (a, b, t) => a + (b - a) * t;
const easeOut = (t) => 1 - Math.pow(1 - clamp(t), 3);
const easeInOut = (t) => {
  t = clamp(t);
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
};
const springOut = (t) => {
  t = clamp(t);
  return 1 - Math.exp(-6.8 * t) * Math.cos(10.0 * t);
};

function hexAlpha(hex, a) {
  const h = hex.replace("#", "");
  return `rgba(${parseInt(h.slice(0,2),16)},${parseInt(h.slice(2,4),16)},${parseInt(h.slice(4,6),16)},${a})`;
}

function rrect(x, y, w, h, r, fill, stroke, lw = 1.5) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
}

// =========================================================================
// Pre-bake sharp 52x52 Wafer & Real Translucent Grad-CAM layers (364x364)
// =========================================================================
const waferCache = {};
function getWaferCanvas(sampleKey, showCam) {
  const key = `${sampleKey}_${showCam ? "cam" : "raw"}`;
  if (waferCache[key]) return waferCache[key];

  const s = DATA.samples[String(sampleKey)];
  const S = 364; // 52 * 7px per die
  const cell = 7;
  const off = document.createElement("canvas");
  off.width = S;
  off.height = S;
  const g = off.getContext("2d");

  // 1. Crisp 52x52 die matrix (Pass silicon blue / Fail laser rose)
  for (let r = 0; r < 52; r++) {
    const row = s.wafer[r];
    for (let c = 0; c < 52; c++) {
      const v = row[c];
      if (v === 0) continue;
      const x = c * cell;
      const y = r * cell;
      if (v === 1) {
        g.fillStyle = C.passDie;
        g.fillRect(x + 0.5, y + 0.5, cell - 1, cell - 1);
      } else {
        g.fillStyle = C.failDie;
        g.fillRect(x + 0.3, y + 0.3, cell - 0.6, cell - 0.6);
        // Subtle hot laser highlight core on fail dies
        g.fillStyle = "rgba(255, 190, 210, 0.35)";
        g.fillRect(x + 2, y + 2, cell - 4, cell - 4);
      }
    }
  }

  // 2. Real Grad-CAM translucent contour glow ONLY if cam_max > 0 (alpha <= 0.40)
  if (showCam && s.gradcam && s.cam_max > 0) {
    const camOff = document.createElement("canvas");
    camOff.width = 52;
    camOff.height = 52;
    const cg = camOff.getContext("2d");
    const imgData = cg.createImageData(52, 52);
    for (let r = 0; r < 52; r++) {
      for (let c = 0; c < 52; c++) {
        if (s.wafer[r][c] === 0) continue;
        const gv = s.gradcam[r][c];
        if (gv < 0.28) continue;
        const norm = clamp((gv - 0.28) / 0.72);
        // Cleanroom thermal cyan -> amber -> laser rose contour glow
        let rr, gg, bb;
        if (norm < 0.5) {
          const u = norm / 0.5;
          rr = Math.round(lerp(56, 251, u));
          gg = Math.round(lerp(189, 191, u));
          bb = Math.round(lerp(248, 36, u));
        } else {
          const u = (norm - 0.5) / 0.5;
          rr = Math.round(lerp(251, 255, u));
          gg = Math.round(lerp(191, 51, u));
          bb = Math.round(lerp(36, 102, u));
        }
        const alpha = Math.round(Math.min(0.40, norm * 0.40) * 255);
        const p = (r * 52 + c) * 4;
        imgData.data[p] = rr;
        imgData.data[p + 1] = gg;
        imgData.data[p + 2] = bb;
        imgData.data[p + 3] = alpha;
      }
    }
    cg.putImageData(imgData, 0, 0);
    g.save();
    g.imageSmoothingEnabled = true;
    g.drawImage(camOff, 0, 0, S, S);
    g.restore();

    // Re-stamp crisp fail die cores on top so fail dies stay razor sharp
    for (let r = 0; r < 52; r++) {
      const row = s.wafer[r];
      for (let c = 0; c < 52; c++) {
        if (row[c] === 2) {
          g.fillStyle = "rgba(255, 51, 102, 0.88)";
          g.fillRect(c * cell + 0.8, r * cell + 0.8, cell - 1.6, cell - 1.6);
        }
      }
    }
  }

  waferCache[key] = off;
  return off;
}

// Draw precision semiconductor silicon wafer disc with metallic ring, orientation notch, optional laser scan & Grad-CAM
function drawWaferDisc(cx, cy, R, sampleKey, opts = {}) {
  const {
    camAlpha = 0,
    scanY = null,       // normalized [0..1] across wafer diameter
    ringColor = C.cyan,
    ringPulse = 0,
    alertRing = false,
  } = opts;

  ctx.save();

  // Outer ambient halo
  if (alertRing) {
    const pulseR = R + 12 + ringPulse * 24;
    ctx.beginPath();
    ctx.arc(cx, cy, pulseR, 0, Math.PI * 2);
    ctx.strokeStyle = hexAlpha(C.rose, (1 - ringPulse) * 0.75);
    ctx.lineWidth = 3.5;
    ctx.stroke();
  }

  // Drop shadow & dark wafer substrate
  ctx.shadowColor = "rgba(0, 0, 0, 0.85)";
  ctx.shadowBlur = R * 0.25;
  ctx.shadowOffsetY = R * 0.06;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.fillStyle = "#070e19";
  ctx.fill();
  ctx.shadowColor = "transparent";

  // Clip inside circular silicon substrate
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, R * 0.96, 0, Math.PI * 2);
  ctx.clip();

  const rawBm = getWaferCanvas(sampleKey, false);
  const drawSize = R * 1.92;
  ctx.drawImage(rawBm, cx - drawSize / 2, cy - drawSize / 2, drawSize, drawSize);

  // Real Grad-CAM reveal (clipped above scanY if scanning, else full alpha)
  const s = DATA.samples[String(sampleKey)];
  if (camAlpha > 0.01 && s.cam_max > 0) {
    const camBm = getWaferCanvas(sampleKey, true);
    ctx.save();
    if (scanY !== null) {
      const cutY = cy - R + scanY * (2 * R);
      ctx.beginPath();
      ctx.rect(cx - R, cy - R, 2 * R, Math.max(0, cutY - (cy - R)));
      ctx.clip();
    }
    ctx.globalAlpha = clamp(camAlpha, 0, 1);
    ctx.drawImage(camBm, cx - drawSize / 2, cy - drawSize / 2, drawSize, drawSize);
    ctx.restore();
  }

  // Cyan laser scan beam
  if (scanY !== null && scanY >= 0 && scanY <= 1) {
    const ly = cy - R + scanY * (2 * R);
    const beamGrad = ctx.createLinearGradient(0, ly - 38, 0, ly + 8);
    beamGrad.addColorStop(0, "rgba(56, 189, 248, 0)");
    beamGrad.addColorStop(0.85, "rgba(56, 189, 248, 0.32)");
    beamGrad.addColorStop(1, "rgba(56, 189, 248, 0.95)");
    ctx.fillStyle = beamGrad;
    ctx.fillRect(cx - R, ly - 38, 2 * R, 46);

    ctx.strokeStyle = "#e0f7ff";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(cx - R, ly);
    ctx.lineTo(cx + R, ly);
    ctx.stroke();
  }
  ctx.restore();

  // Machined metallic silicon wafer bevel ring
  const rimGrad = ctx.createLinearGradient(cx - R, cy - R, cx + R, cy + R);
  rimGrad.addColorStop(0, alertRing ? C.rose : "rgba(186, 230, 253, 0.65)");
  rimGrad.addColorStop(0.5, alertRing ? "#9f1239" : "rgba(56, 189, 248, 0.25)");
  rimGrad.addColorStop(1, alertRing ? C.rose : "rgba(148, 163, 184, 0.45)");
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.strokeStyle = rimGrad;
  ctx.lineWidth = alertRing ? 3.2 : 2.2;
  ctx.stroke();

  // Bottom semiconductor alignment notch (V-notch)
  const notchY = cy + R - 1;
  ctx.fillStyle = C.bg;
  ctx.beginPath();
  ctx.moveTo(cx - 7, notchY + 2);
  ctx.lineTo(cx, notchY - 8);
  ctx.lineTo(cx + 7, notchY + 2);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = alertRing ? C.rose : hexAlpha(ringColor, 0.7);
  ctx.lineWidth = 1.6;
  ctx.stroke();

  ctx.restore();
}

function drawStageBg(t, accent = C.cyan, gx = W * 0.5, gy = H * 0.52, gAlpha = 0.14) {
  ctx.fillStyle = C.bg;
  ctx.fillRect(0, 0, W, H);

  // Subtle cleanroom metrology grid
  ctx.strokeStyle = "rgba(148, 180, 220, 0.032)";
  ctx.lineWidth = 1;
  for (let x = 64; x < W; x += 64) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
  }
  for (let y = 64; y < H; y += 64) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  // Ambient studio glow
  const g = ctx.createRadialGradient(gx, gy, 16, gx, gy, 540);
  g.addColorStop(0, hexAlpha(accent, gAlpha));
  g.addColorStop(0.55, hexAlpha(accent, gAlpha * 0.22));
  g.addColorStop(1, "rgba(4,7,13,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);

  // Bottom timeline progress hairline
  ctx.fillStyle = "rgba(255,255,255,0.06)";
  ctx.fillRect(0, H - 3, W, 3);
  ctx.fillStyle = accent;
  ctx.fillRect(0, H - 3, W * clamp(t / DURATION), 3);
}

function drawMainHeadline(text, y = 76, align = "left", x = 68, alpha = 1) {
  ctx.save();
  ctx.globalAlpha = clamp(alpha);
  ctx.fillStyle = C.text;
  ctx.font = `800 42px ${C.font}`;
  ctx.textAlign = align;
  ctx.textBaseline = "alphabetic";
  ctx.fillText(text, x, y);
  ctx.restore();
}

function drawPill(x, y, text, color, bgAlpha = 0.16, align = "left") {
  ctx.save();
  ctx.font = `700 17px ${C.mono}`;
  const tw = ctx.measureText(text).width;
  const pw = tw + 34;
  const ph = 38;
  const bx = align === "center" ? x - pw / 2 : (align === "right" ? x - pw : x);
  rrect(bx, y, pw, ph, 19, hexAlpha(color, bgAlpha), hexAlpha(color, 0.8), 1.6);
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, bx + pw / 2, y + ph / 2 + 0.5);
  ctx.restore();
}

// =========================================================================
// Master 6-Scene Timeline Renderer: t in [0.0, 27.0]
// =========================================================================
function drawAtTime(t) {
  t = clamp(t, 0, DURATION);

  // -----------------------------------------------------------------------
  // SCENE 1 (0.0–4.5s) | Hook: Scan wafers. Catch overlapping defects.
  // -----------------------------------------------------------------------
  if (t < 4.5) {
    const isMix = t >= 2.3;
    drawStageBg(t, C.cyan, W / 2, 396, 0.18);
    drawMainHeadline("Scan wafers. Catch overlapping defects.", 78, "center", W / 2, easeOut(map(t, 0, 0.45)));

    if (!isMix) {
      // [2] Donut slides in + laser scans top->bottom revealing real Grad-CAM
      const slideIn = springOut(map(t, 0.0, 0.55));
      const scanP = map(t, 0.45, 1.55);
      const camReveal = scanP > 0 ? 1.0 : 0.0;
      const cx = lerp(W / 2 - 90, W / 2, clamp(slideIn));
      const cy = 398;
      const R = 198;

      drawWaferDisc(cx, cy, R, "2", {
        camAlpha: camReveal,
        scanY: scanP < 1 ? scanP : null,
      });

      // Lock-on callout pill after laser crosses donut ring
      if (t >= 1.15) {
        const p = springOut(map(t, 1.15, 1.55));
        ctx.save();
        ctx.globalAlpha = clamp(p);
        // Clean leader line from wafer right edge to callout
        ctx.strokeStyle = hexAlpha(C.cyan, 0.7);
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(cx + R * 0.74, cy - 36);
        ctx.lineTo(cx + R + 42, cy - 72);
        ctx.lineTo(cx + R + 62, cy - 72);
        ctx.stroke();
        drawPill(cx + R + 68, cy - 91, "Donut · 100%", C.cyan, 0.16, "left");
        ctx.fillStyle = C.muted;
        ctx.font = `600 13.5px ${C.mono}`;
        ctx.textAlign = "left";
        ctx.fillText("Real ResNet-18 Grad-CAM", cx + R + 76, cy - 34);
        ctx.restore();
      }
    } else {
      // [5] 2-Defect Mix (cam_max == 0 -> NO Grad-CAM! Pure sharp dies + laser flash)
      const localT = t - 2.3;
      const pop = springOut(map(localT, 0.0, 0.42));
      const scanP = map(localT, 0.15, 1.05);
      const cx = W / 2;
      const cy = 398;
      const R = 198 * clamp(0.88 + 0.12 * pop, 0.5, 1.02);

      drawWaferDisc(cx, cy, R, "5", {
        camAlpha: 0,
        scanY: scanP < 1 ? scanP : null,
      });

      if (localT >= 0.65) {
        const p1 = springOut(map(localT, 0.65, 1.05));
        const p2 = springOut(map(localT, 0.85, 1.25));
        ctx.save();
        ctx.globalAlpha = clamp(p1);
        drawPill(cx - R - 48, cy - 64, "Edge-Loc 100%", C.failDie, 0.18, "right");
        ctx.restore();
        ctx.save();
        ctx.globalAlpha = clamp(p2);
        drawPill(cx + R + 48, cy + 28, "Random 100%", C.cyan, 0.18, "left");
        ctx.restore();
      }
    }
    return;
  }

  // -----------------------------------------------------------------------
  // SCENE 2 (4.5–11.5s) | OOD Showdown: Never-seen defect combo? Blocked.
  // -----------------------------------------------------------------------
  if (t < 11.5) {
    const localT = t - 4.5;
    const split = easeInOut(map(localT, 0.9, 1.75));
    const blocked = localT >= 3.0;
    const accent = blocked ? C.rose : C.cyan;
    const pulse = (localT * 1.1) % 1;

    drawStageBg(t, accent, lerp(W * 0.5, 920, split), 400, blocked ? 0.22 : 0.14);
    drawMainHeadline("Never-seen defect combo? Blocked.", 76, "left", 68, easeOut(map(localT, 0, 0.4)));

    if (split < 0.05) {
      // Unseen 3-Mix drops into center before splitting
      const drop = springOut(map(localT, 0, 0.65));
      drawWaferDisc(W / 2, lerp(250, 404, clamp(drop)), 192, "6", { camAlpha: 0 });
      drawPill(W / 2, 624, "Unseen 3-Mix Wafer (Held Out)", C.amber, 0.15, "center");
      return;
    }

    const panelA = easeOut(map(localT, 1.1, 1.75));
    ctx.save();
    ctx.globalAlpha = panelA;

    // LEFT PANEL: Standard OOD (MSP) — flatlined & MISSED
    rrect(68, 126, 540, 542, 20, "#090e17", "#1e2a3b", 1.5);
    ctx.fillStyle = C.muted;
    ctx.font = `700 22px ${C.font}`;
    ctx.textAlign = "left";
    ctx.fillText("Standard OOD (MSP)", 102, 174);

    drawWaferDisc(338, 344, 122, "6", { camAlpha: 0, ringColor: "#475569" });

    // Flatlined MSP confidence bar
    ctx.fillStyle = C.dim;
    ctx.font = `600 14px ${C.mono}`;
    ctx.fillText(`AUROC ${DATA.track_b.msp_auroc.toFixed(2)}  ·  ${DATA.track_b.msp_fpr95_pct}% false alarms`, 102, 514);
    rrect(102, 532, 472, 16, 8, "#141d2b");
    rrect(102, 532, 56, 16, 8, "#475569");

    // MISSED stamp
    if (localT >= 2.2) {
      const sp = springOut(map(localT, 2.2, 2.65));
      ctx.save();
      ctx.translate(338, 608);
      ctx.scale(lerp(1.3, 1.0, clamp(sp)), lerp(1.3, 1.0, clamp(sp)));
      rrect(-104, -24, 208, 48, 10, "rgba(100,116,139,0.14)", "#64748b", 2.2);
      ctx.fillStyle = "#94a3b8";
      ctx.font = `800 24px ${C.mono}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("MISSED", 0, 1);
      ctx.restore();
    }

    // RIGHT PANEL: EdgeWafer-AD — Multiplicity gauge surges past 2.15 -> 2.88 + BLOCKED
    rrect(648, 126, 564, 542, 20, "#0b1220", blocked ? hexAlpha(C.rose, 0.85) : C.border, blocked ? 2.2 : 1.5);
    ctx.fillStyle = C.text;
    ctx.font = `700 22px ${C.font}`;
    ctx.textAlign = "left";
    ctx.fillText("EdgeWafer-AD", 682, 174);

    const scanP = map(localT, 1.75, 2.85);
    drawWaferDisc(930, 336, 124, "6", {
      camAlpha: scanP > 0 ? 1.0 : 0.0,
      scanY: scanP < 1 ? scanP : null,
      ringColor: blocked ? C.rose : C.cyan,
      ringPulse: pulse,
      alertRing: blocked,
    });

    // Defect Multiplicity animated gauge (0.0 -> 2.88 crossing threshold 2.15)
    const gaugeP = easeOut(map(localT, 2.0, 3.2));
    const curMult = lerp(0.4, DATA.samples["6"].multiplicity, gaugeP);
    const gx = 682, gy = 524, gw = 496, gh = 18;
    const threshX = gx + (DATA.track_b.threshold / 3.4) * gw;
    const valW = (curMult / 3.4) * gw;

    ctx.fillStyle = C.muted;
    ctx.font = `600 14px ${C.mono}`;
    ctx.textAlign = "left";
    ctx.fillText("Defect Multiplicity", gx, gy - 14);
    ctx.fillStyle = curMult > 2.15 ? C.rose : C.cyan;
    ctx.font = `800 22px ${C.mono}`;
    ctx.textAlign = "right";
    ctx.fillText(`${curMult.toFixed(2)}`, gx + gw, gy - 12);

    rrect(gx, gy, gw, gh, 9, "#152134");
    rrect(gx, gy, Math.max(12, valW), gh, 9, curMult > 2.15 ? C.rose : C.cyan);

    // Red threshold marker at 2.15
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(threshX, gy - 6); ctx.lineTo(threshX, gy + gh + 6); ctx.stroke();
    ctx.fillStyle = C.amber;
    ctx.font = `700 12px ${C.mono}`;
    ctx.textAlign = "center";
    ctx.fillText("2.15", threshX, gy + gh + 20);

    if (blocked) {
      const bp = springOut(map(localT, 3.0, 3.5));
      ctx.save();
      ctx.globalAlpha = clamp(bp);
      drawPill(930, 582, "UNSEEN ANOMALY BLOCKED", C.rose, 0.22, "center");
      ctx.fillStyle = C.emerald;
      ctx.font = `700 14px ${C.mono}`;
      ctx.textAlign = "center";
      ctx.fillText(`${DATA.track_b.mult_auroc.toFixed(4)} AUROC  ·  ${DATA.track_b.mult_fpr95_pct.toFixed(2)}% FPR95 (−${DATA.track_b.fpr_drop_pts}pt)`, 930, 644);
      ctx.restore();
    }
    ctx.restore();
    return;
  }

  // -----------------------------------------------------------------------
  // SCENE 3 (11.5–17.5s) | CPU Speed Race: 493 wafers/sec. No GPU needed.
  // -----------------------------------------------------------------------
  if (t < 17.5) {
    const localT = t - 11.5;
    drawStageBg(t, C.emerald, W * 0.65, 500, 0.18);
    drawMainHeadline(`${Math.round(DATA.track_a.static_int8.throughput_wps)} wafers/sec. No GPU needed.`, 76, "left", 68, easeOut(map(localT, 0, 0.4)));

    // Top-right hero summary pill (compact for generous breathing room from headline)
    const pillA = easeOut(map(localT, 0.6, 1.1));
    ctx.save();
    ctx.globalAlpha = pillA;
    drawPill(1212, 42, `${DATA.track_a.speedup}× Faster · −${DATA.track_a.size_drop_pct}% Size · ${DATA.track_a.static_int8.calibrated_macro_f1.toFixed(4)} F1`, C.emerald, 0.16, "right");
    ctx.restore();

    const fp32 = DATA.track_a.fp32;
    const int8 = DATA.track_a.static_int8;

    const lanes = [
      {
        y: 158,
        title: "FP32 Baseline",
        meta: `${fp32.size_mb.toFixed(2)} MB  ·  ${fp32.throughput_wps.toFixed(1)} wafers/s  ·  ${fp32.latency_ms.toFixed(2)} ms`,
        col: "#476285",
        textCol: C.muted,
        speed: 95,       // px/sec
        spacing: 210,
        count: 6,
      },
      {
        y: 424,
        title: "Static QDQ INT8  (2-Thread CPU)",
        meta: `${int8.size_mb.toFixed(2)} MB  ·  ${int8.throughput_wps.toFixed(1)} wafers/s  ·  ${int8.latency_ms.toFixed(2)} ms`,
        col: C.emerald,
        textCol: C.emerald,
        speed: 95 * DATA.track_a.speedup, // 3.75x visual speed!
        spacing: 138,
        count: 10,
      },
    ];

    const sampleOrder = ["2", "5", "6", "7"];
    lanes.forEach((lane, lIdx) => {
      rrect(68, lane.y, 1144, 224, 20, C.panel, lIdx === 1 ? hexAlpha(C.emerald, 0.65) : C.border, lIdx === 1 ? 2 : 1.4);

      ctx.fillStyle = lIdx === 1 ? C.text : C.muted;
      ctx.font = `700 22px ${C.font}`;
      ctx.textAlign = "left";
      ctx.fillText(lane.title, 100, lane.y + 42);

      ctx.fillStyle = lane.textCol;
      ctx.font = `700 16px ${C.mono}`;
      ctx.textAlign = "right";
      ctx.fillText(lane.meta, 1180, lane.y + 42);

      // Conveyor track box
      const tx = 100, ty = lane.y + 68, tw = 1080, th = 128;
      rrect(tx, ty, tw, th, 14, "#050912", hexAlpha(lane.col, 0.35), 1.2);

      ctx.save();
      ctx.beginPath();
      ctx.roundRect(tx + 2, ty + 2, tw - 4, th - 4, 12);
      ctx.clip();

      // Track laser lines
      ctx.strokeStyle = hexAlpha(lane.col, 0.25);
      ctx.lineWidth = 1.5;
      ctx.setLineDash([12, 12]);
      ctx.lineDashOffset = -(localT * lane.speed);
      ctx.beginPath();
      ctx.moveTo(tx, ty + th / 2);
      ctx.lineTo(tx + tw, ty + th / 2);
      ctx.stroke();
      ctx.setLineDash([]);

      const span = lane.count * lane.spacing;
      for (let i = 0; i < lane.count; i++) {
        const wx = tx - 70 + ((i * lane.spacing + localT * lane.speed) % span);
        const wy = ty + th / 2;
        if (lIdx === 1) {
          // Emerald speed trail behind fast INT8 wafers
          const trail = ctx.createLinearGradient(wx - 72, wy, wx, wy);
          trail.addColorStop(0, "rgba(52,211,153,0)");
          trail.addColorStop(1, "rgba(52,211,153,0.28)");
          ctx.fillStyle = trail;
          ctx.fillRect(wx - 72, wy - 30, 72, 60);
        }
        drawWaferDisc(wx, wy, 44, sampleOrder[i % sampleOrder.length], {
          camAlpha: 0,
          ringColor: lane.col,
        });
      }
      ctx.restore();
    });
    return;
  }

  // -----------------------------------------------------------------------
  // SCENE 4 (17.5–21.5s) | Interactive Inspector: Inspect every wafer in the browser.
  // -----------------------------------------------------------------------
  if (t < 21.5) {
    const localT = t - 17.5;
    const picked4Mix = localT >= 0.95;
    const camOn = localT >= 2.1;
    const activeKey = picked4Mix ? "7" : "2";
    const s = DATA.samples[activeKey];

    drawStageBg(t, picked4Mix ? C.rose : C.cyan, 440, 410, 0.16);
    drawMainHeadline("Inspect every wafer in the browser.", 74, "left", 68, easeOut(map(localT, 0, 0.35)));

    // Clean dark browser window frame
    const bx = 68, by = 112, bw = 1144, bh = 562;
    rrect(bx, by, bw, bh, 18, "#080e18", C.border, 1.8);
    // Browser chrome bar
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, 46, [18, 18, 0, 0]);
    ctx.fillStyle = "#0e1726";
    ctx.fill();
    ctx.restore();
    ["#ff5f56", "#ffbd2e", "#27c93f"].forEach((col, i) => {
      ctx.beginPath(); ctx.arc(bx + 24 + i * 19, by + 23, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = col; ctx.fill();
    });
    rrect(bx + 360, by + 9, 424, 28, 14, "#060b14", "#1f3047", 1.1);
    ctx.fillStyle = C.muted;
    ctx.font = `600 13px ${C.mono}`;
    ctx.textAlign = "center";
    ctx.fillText("yuheng-66.github.io/edgewafer-ad", bx + 572, by + 28);

    // Top sample selector pills inside browser
    const tabs = [
      { key: "2", label: "[2] Donut" },
      { key: "5", label: "[5] 2-Defect Mix" },
      { key: "6", label: "[6] Unseen 3-Mix" },
      { key: "7", label: "[7] Unseen 4-Mix" },
    ];
    tabs.forEach((tb, i) => {
      const tx = bx + 36 + i * 210;
      const ty = by + 70;
      const isAct = tb.key === activeKey;
      rrect(tx, ty, 194, 38, 10, isAct ? "rgba(56,189,248,0.18)" : "#0d1624", isAct ? C.cyan : C.border, isAct ? 1.8 : 1.2);
      ctx.fillStyle = isAct ? "#ffffff" : C.muted;
      ctx.font = `600 13.5px ${C.mono}`;
      ctx.textAlign = "center";
      ctx.fillText(tb.label, tx + 97, ty + 24);
    });

    // Left: Large wafer viewport
    drawWaferDisc(bx + 280, by + 332, 166, activeKey, {
      camAlpha: camOn ? easeOut(map(localT, 2.1, 2.55)) : 0,
      ringColor: s.is_ood ? C.rose : C.cyan,
      alertRing: s.is_ood && camOn,
      ringPulse: (localT * 1.2) % 1,
    });

    // Right: Minimalist Inspector controls & OOD readout
    const rx = bx + 530, ry = by + 150;
    rrect(rx, ry, 560, 366, 16, "#0c1422", C.border, 1.4);

    ctx.fillStyle = C.text;
    ctx.font = `700 24px ${C.font}`;
    ctx.textAlign = "left";
    ctx.fillText(s.title, rx + 28, ry + 48);
    drawPill(rx + 532, ry + 22, s.is_ood ? "OOD ALERT" : "IN-DISTRIBUTION", s.is_ood ? C.rose : C.emerald, 0.18, "right");

    // Grad-CAM Toggle row
    rrect(rx + 28, ry + 86, 504, 62, 12, "#080f1a", camOn ? hexAlpha(C.cyan, 0.7) : C.border, 1.4);
    ctx.fillStyle = C.text;
    ctx.font = `600 17px ${C.font}`;
    ctx.fillText("ResNet-18 Grad-CAM Overlay", rx + 48, ry + 123);
    // Toggle switch
    const swX = rx + 462, swY = ry + 103;
    rrect(swX, swY, 52, 28, 14, camOn ? C.cyan : "#233349");
    ctx.beginPath();
    ctx.arc(camOn ? swX + 38 : swX + 14, swY + 14, 10, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();

    // OOD Multiplicity readout
    rrect(rx + 28, ry + 170, 504, 166, 12, "#080f1a", s.is_ood ? hexAlpha(C.rose, 0.55) : C.border, 1.4);
    ctx.fillStyle = C.muted;
    ctx.font = `600 14px ${C.mono}`;
    ctx.fillText("EXPECTED DEFECT MULTIPLICITY", rx + 48, ry + 204);
    ctx.fillStyle = s.is_ood ? C.rose : C.cyan;
    ctx.font = `800 38px ${C.mono}`;
    ctx.fillText(`${s.multiplicity.toFixed(2)}`, rx + 48, ry + 256);
    ctx.fillStyle = C.muted;
    ctx.font = `600 13.5px ${C.mono}`;
    ctx.fillText(s.is_ood ? "> 2.15  ·  Unseen 4-Mix Flagged" : "< 2.15  ·  Normal ID Pass", rx + 168, ry + 250);

    // Top predicted labels pills
    const preds = s.pred_labels.slice(0, 3);
    preds.forEach((lbl, i) => {
      const pct = Math.round((s.probs[lbl] || 0) * 100);
      rrect(rx + 48 + i * 158, ry + 282, 146, 34, 8, "#111e30", "#263c57", 1.1);
      ctx.fillStyle = C.text;
      ctx.font = `600 13px ${C.mono}`;
      ctx.textAlign = "center";
      ctx.fillText(`${lbl} ${pct}%`, rx + 48 + i * 158 + 73, ry + 304);
    });

    // Animated cursor moving to [7] Unseen 4-Mix then to Grad-CAM toggle
    let curX = bx + 540, curY = by + 170;
    if (localT < 1.2) {
      const p = easeInOut(map(localT, 0.25, 0.92));
      curX = lerp(bx + 540, bx + 762, p);
      curY = lerp(by + 180, by + 90, p);
    } else {
      const p = easeInOut(map(localT, 1.35, 2.05));
      curX = lerp(bx + 762, swX + 26, p);
      curY = lerp(by + 90, swY + 14, p);
    }
    ctx.save();
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#04070d";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(curX, curY);
    ctx.lineTo(curX, curY + 22);
    ctx.lineTo(curX + 6, curY + 16);
    ctx.lineTo(curX + 15, curY + 16);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
    return;
  }

  // -----------------------------------------------------------------------
  // SCENE 5 (21.5–25.0s) | Real-World Proof: Verified across 3 seeds & real fab lots.
  // -----------------------------------------------------------------------
  if (t < 25.0) {
    const localT = t - 21.5;
    drawStageBg(t, C.cyan, W / 2, 320, 0.16);
    drawMainHeadline("Verified across 3 seeds & real fab lots.", 80, "center", W / 2, easeOut(map(localT, 0, 0.45)));

    // Minimalist silicon wafer halo ring centered above baseline
    const ringP = springOut(map(localT, 0.1, 0.65));
    const hx = W / 2, hy = 250, hr = 78 * clamp(ringP, 0.4, 1.03);
    ctx.save();
    ctx.strokeStyle = hexAlpha(C.cyan, 0.65);
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.arc(hx, hy, hr, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = hexAlpha(C.cyan, 0.18);
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(hx, hy, hr + 14, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = C.cyan;
    ctx.font = `700 13px ${C.mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("EDGEWAFER-AD", hx, hy);
    ctx.restore();

    // Horizontal metrology baseline
    ctx.strokeStyle = hexAlpha(C.cyan, 0.28);
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(96, 420); ctx.lineTo(1184, 420); ctx.stroke();

    const metrics = [
      {
        val: `${DATA.v3.three_seed_f1.toFixed(4)}`,
        sub: `3-Seed F1 · ${DATA.track_b.mult_fpr95_pct.toFixed(2)}% OOD FPR95`,
        col: C.cyan,
        delay: 0.45,
      },
      {
        val: `${Math.round(DATA.track_a.static_int8.throughput_wps)} /s`,
        sub: `CPU INT8 · ${DATA.track_a.static_int8.size_mb.toFixed(2)} MB`,
        col: C.emerald,
        delay: 0.95,
      },
      {
        val: `${DATA.v3.wm811k_defect8_f1.toFixed(4)}`,
        sub: `WM-811K Defect-8 · ${DATA.v3.lot_overlap_aware} Leakage`,
        col: C.rose,
        delay: 1.45,
      },
    ];

    metrics.forEach((m, i) => {
      const p = springOut(map(localT, m.delay, m.delay + 0.55));
      const mx = 266 + i * 374;
      const my = 516 + (1 - p) * 26;
      ctx.save();
      ctx.globalAlpha = clamp(p);
      // Baseline tick dot
      ctx.fillStyle = m.col;
      ctx.beginPath(); ctx.arc(mx, 420, 5.5, 0, Math.PI * 2); ctx.fill();
      ctx.textAlign = "center";
      ctx.fillStyle = m.col;
      ctx.font = `800 58px ${C.font}`;
      ctx.fillText(m.val, mx, my);
      ctx.fillStyle = C.muted;
      ctx.font = `600 17px ${C.mono}`;
      ctx.fillText(m.sub, mx, my + 42);
      ctx.restore();
    });
    return;
  }

  // -----------------------------------------------------------------------
  // SCENE 6 (25.0–27.0s) | End Mark (Settled static for 1.85s tail)
  // -----------------------------------------------------------------------
  const localT = t - 25.0;
  const fade = easeOut(map(localT, 0.0, 0.15));
  drawStageBg(t, C.cyan, W / 2, H / 2 - 20, 0.16 * fade);

  ctx.save();
  ctx.globalAlpha = fade;

  // Precision silicon wafer wireframe mark with orientation notch
  const cx = W / 2, cy = 246, R = 64;
  ctx.strokeStyle = C.cyan;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.stroke();

  // Subtle internal wafer die reticle lines
  ctx.save();
  ctx.beginPath(); ctx.arc(cx, cy, R - 4, 0, Math.PI * 2); ctx.clip();
  ctx.strokeStyle = "rgba(56,189,248,0.22)";
  ctx.lineWidth = 1;
  for (let d = -48; d <= 48; d += 16) {
    ctx.beginPath(); ctx.moveTo(cx + d, cy - R); ctx.lineTo(cx + d, cy + R); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - R, cy + d); ctx.lineTo(cx + R, cy + d); ctx.stroke();
  }
  ctx.restore();

  // Bottom notch on mark
  ctx.fillStyle = C.bg;
  ctx.beginPath();
  ctx.moveTo(cx - 6, cy + R + 2);
  ctx.lineTo(cx, cy + R - 7);
  ctx.lineTo(cx + 6, cy + R + 2);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = C.cyan;
  ctx.lineWidth = 1.8;
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.fillStyle = C.text;
  ctx.font = `800 70px ${C.font}`;
  ctx.fillText("EdgeWafer-AD", W / 2, 410);

  ctx.fillStyle = C.cyan;
  ctx.font = `600 24px ${C.mono}`;
  ctx.fillText("yuheng-66.github.io/edgewafer-ad", W / 2, 468);
  ctx.restore();
}

// =========================================================================
// Deterministic Frame API + 60fps Interactive Loop
// =========================================================================
let curTime = 0, playing = true, lastTs = 0, rafId = null;
const scrub = document.getElementById("scrub");
const timeLbl = document.getElementById("timeLbl");
const btnPlay = document.getElementById("btnPlay");

function syncUI() {
  scrub.value = Math.round(curTime * 60);
  timeLbl.textContent = `${curTime.toFixed(2)}s / 27.0s`;
  btnPlay.textContent = playing ? "Pause" : "Play";
}

window.renderFrame = function renderFrame(frameIdx, totalFrames = 810) {
  playing = false;
  if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
  curTime = clamp((frameIdx / totalFrames) * DURATION, 0, DURATION);
  drawAtTime(curTime);
  syncUI();
  return curTime;
};

function loop(ts) {
  if (!lastTs) lastTs = ts;
  const dt = Math.min(50, ts - lastTs) / 1000;
  lastTs = ts;
  if (playing) curTime = (curTime + dt) % DURATION;
  drawAtTime(curTime);
  syncUI();
  rafId = requestAnimationFrame(loop);
}

btnPlay.onclick = () => { playing = !playing; syncUI(); };
document.getElementById("btnReplay").onclick = () => { curTime = 0; playing = true; syncUI(); };
scrub.oninput = (e) => { playing = false; curTime = Number(e.target.value) / 60; drawAtTime(curTime); syncUI(); };
document.querySelectorAll(".beat").forEach((b) => {
  b.onclick = () => { curTime = Number(b.dataset.s); playing = true; syncUI(); };
});
window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); playing = !playing; }
  if (e.code === "ArrowRight") { playing = false; curTime = (curTime + (e.shiftKey ? 0.5 : 1/30)) % DURATION; }
  if (e.code === "ArrowLeft") { playing = false; curTime = (curTime - (e.shiftKey ? 0.5 : 1/30) + DURATION) % DURATION; }
  drawAtTime(curTime); syncUI();
});

drawAtTime(0);
rafId = requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def write_launch_html(payload):
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(payload, separators=(",", ":")))
    LAUNCH_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {LAUNCH_HTML} ({LAUNCH_HTML.stat().st_size // 1024} KB)")


def generate_audio(out_wav: Path):
    sr = 48000
    n_total = int(sr * DURATION)
    L = [0.0] * n_total
    R = [0.0] * n_total

    def add_tone(t0, dur, f0, f1=None, amp=0.18, pan=0.0, attack=0.005, release=0.05):
        if f1 is None:
            f1 = f0
        i0 = max(0, int(t0 * sr))
        n = int(dur * sr)
        gL = math.cos((pan + 1) * math.pi / 4)
        gR = math.sin((pan + 1) * math.pi / 4)
        phase = 0.0
        for k in range(n):
            idx = i0 + k
            if idx >= n_total:
                break
            u = k / max(1, n - 1)
            freq = f0 + (f1 - f0) * u
            phase += 2.0 * math.pi * freq / sr
            tk = k / sr
            env = 1.0
            if tk < attack:
                env = tk / max(1e-6, attack)
            elif (dur - tk) < release:
                env = max(0.0, (dur - tk) / max(1e-6, release))
            val = (math.sin(phase) + 0.22 * math.sin(phase * 2.0)) * amp * env
            L[idx] += val * gL
            R[idx] += val * gR

    def add_sweep(t0, dur, f0, f1, amp=0.14, pan=0.0):
        add_tone(t0, dur, f0, f1, amp=amp, pan=pan, attack=0.04, release=dur * 0.45)

    def add_click(t0, amp=0.22, pan=0.0):
        add_tone(t0, 0.018, 2600, 1900, amp=amp, pan=pan, attack=0.001, release=0.015)

    def add_chime(t0, freqs, step=0.06, dur=0.28, amp=0.16):
        for i, f in enumerate(freqs):
            pan = -0.25 + 0.5 * (i / max(1, len(freqs) - 1))
            add_tone(t0 + i * step, dur, f, f, amp=amp, pan=pan, attack=0.004, release=dur * 0.8)

    # Low cleanroom ambient bed (smoothly fades out before 26.8s)
    for k in range(n_total):
        t = k / sr
        fade = min(1.0, t / 0.8) * min(1.0, max(0.0, (26.8 - t) / 1.2))
        bed = (
            0.022 * math.sin(2 * math.pi * 82.41 * t)
            + 0.014 * math.sin(2 * math.pi * 123.47 * t + 0.5)
            + 0.009 * math.sin(2 * math.pi * 164.81 * t + 1.2)
        ) * fade
        L[k] += bed
        R[k] += bed

    # Scene 1: Laser sweeps & lock-on chimes
    add_sweep(0.45, 1.05, 320, 960, amp=0.12, pan=0.0)
    add_chime(1.15, [880.0, 1318.5], step=0.05, dur=0.18, amp=0.18)
    add_sweep(2.45, 0.85, 380, 1120, amp=0.12, pan=0.0)
    add_chime(2.95, [783.99, 1046.5, 1318.5], step=0.05, dur=0.20, amp=0.17)

    # Scene 2: OOD drop, split, crimson alert pulse
    add_tone(4.60, 0.22, 160, 90, amp=0.20, pan=0.0, attack=0.005, release=0.18)
    add_sweep(6.25, 0.95, 280, 880, amp=0.12, pan=0.35)
    add_chime(7.50, [659.25, 493.88, 659.25], step=0.08, dur=0.22, amp=0.20)

    # Scene 3: CPU speed race rhythmic ticks (emerald lane 3.75x tempo)
    for i in range(18):
        add_click(11.8 + i * 0.30, amp=0.09, pan=0.25)
    add_chime(12.1, [523.25, 783.99, 1046.5], step=0.06, dur=0.30, amp=0.16)

    # Scene 4: Browser clicks & Grad-CAM toggle chime
    add_click(18.45, amp=0.24, pan=0.15)
    add_click(19.60, amp=0.24, pan=0.20)
    add_chime(19.65, [740.0, 987.77], step=0.05, dur=0.20, amp=0.15)

    # Scene 5: 3 proof numbers illuminate sequentially
    add_chime(21.95, [523.25], step=0.05, dur=0.26, amp=0.17)
    add_chime(22.45, [659.25], step=0.05, dur=0.26, amp=0.17)
    add_chime(22.95, [783.99, 1046.5], step=0.06, dur=0.36, amp=0.18)

    # Scene 6: Clean crystalline closing resolve
    add_chime(25.05, [440.0, 659.25, 880.0], step=0.06, dur=0.85, amp=0.18)

    with wave.open(str(out_wav), "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        buf = bytearray(n_total * 4)
        for i in range(n_total):
            lv = max(-0.95, min(0.95, L[i]))
            rv = max(-0.95, min(0.95, R[i]))
            struct.pack_into("<hh", buf, i * 4, int(lv * 32767), int(rv * 32767))
        wf.writeframes(buf)


def capture_frames(frames_dir: Path):
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if not Path(chrome).exists():
        raise RuntimeError(f"Google Chrome not found at {chrome}")

    capture_js = f"""
import {{ spawn }} from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const CHROME = {json.dumps(chrome)};
const PORT = 9231;
const URL = {json.dumps(LAUNCH_HTML.as_uri())};
const OUT_DIR = {json.dumps(str(frames_dir))};
const TOTAL = {TOTAL_FRAMES};

const chrome = spawn(CHROME, [
  "--headless=new",
  `--remote-debugging-port=${{PORT}}`,
  "--no-first-run",
  "--no-default-browser-check",
  "--window-size=1280,820",
  `--user-data-dir=${{path.join(OUT_DIR, "..", "chrome-prof")}}`,
  "about:blank",
], {{ stdio: "ignore" }});

async function waitForCDP() {{
  for (let i = 0; i < 60; i++) {{
    try {{
      const res = await fetch(`http://127.0.0.1:${{PORT}}/json/list`);
      const list = await res.json();
      const page = list.find(t => t.type === "page" && t.webSocketDebuggerUrl);
      if (page) return page.webSocketDebuggerUrl;
    }} catch {{}}
    await new Promise(r => setTimeout(r, 150));
  }}
  throw new Error("Chrome CDP did not start");
}}

try {{
  const wsUrl = await waitForCDP();
  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => {{ ws.onopen = res; ws.onerror = rej; }});
  let seq = 0;
  const pending = new Map();
  ws.onmessage = (ev) => {{
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {{
      const {{ res, rej }} = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message));
      else res(msg.result);
    }}
  }};
  const send = (method, params = {{}}) => new Promise((res, rej) => {{
    const id = ++seq;
    pending.set(id, {{ res, rej }});
    ws.send(JSON.stringify({{ id, method, params }}));
  }});

  await send("Page.enable");
  await send("Runtime.enable");
  await send("Page.navigate", {{ url: URL }});
  for (let i = 0; i < 60; i++) {{
    const r = await send("Runtime.evaluate", {{ expression: "typeof window.renderFrame === 'function'" }});
    if (r.result?.value === true) break;
    await new Promise(r => setTimeout(r, 100));
  }}

  for (let i = 0; i < TOTAL; i++) {{
    const r = await send("Runtime.evaluate", {{
      expression: `window.renderFrame(${{i}}, ${{TOTAL}}); document.getElementById('cv').toDataURL('image/png')`,
      returnByValue: true,
    }});
    const dataUrl = r.result?.value;
    if (!dataUrl || !dataUrl.startsWith("data:image/png;base64,")) {{
      throw new Error(`Failed to capture frame ${{i}}`);
    }}
    const buf = Buffer.from(dataUrl.slice("data:image/png;base64,".length), "base64");
    fs.writeFileSync(path.join(OUT_DIR, `frame_${{String(i).padStart(4, "0")}}.png`), buf);
    if (i % 150 === 0 || i === TOTAL - 1) console.log(`Captured frame ${{i + 1}}/${{TOTAL}}`);
  }}
  ws.close();
}} finally {{
  chrome.kill("SIGKILL");
}}
"""
    js_path = frames_dir.parent / "capture.mjs"
    js_path.write_text(capture_js, encoding="utf-8")
    subprocess.check_call(["node", str(js_path)])

    for idx, dst in KEYFRAMES:
        src = frames_dir / f"frame_{idx:04d}.png"
        shutil.copy2(src, dst)


def encode_media(frames_dir: Path, raw_wav: Path):
    mp4_path = DEMO_DIR / "edgewafer-demo.mp4"
    gif_path = DEMO_DIR / "edgewafer-demo.gif"
    pal_path = frames_dir.parent / "palette.png"

    # Two-pass loudnorm measurement for exact -14 LUFS and TP < -1.0 dBTP
    probe = subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_wav),
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=7:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, check=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr, re.S)
    if m:
        stats = json.loads(m.group(0))
        af = (
            f"loudnorm=I=-14:TP=-1.5:LRA=7:linear=true:"
            f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}"
        )
    else:
        af = "loudnorm=I=-14:TP=-1.5:LRA=7"

    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error",
        "-framerate", str(FPS),
        "-i", str(frames_dir / "frame_%04d.png"),
        "-i", str(raw_wav),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
        "-movflags", "+faststart",
        "-af", af, "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
        "-t", f"{DURATION:.1f}",
        str(mp4_path),
    ])

    # 17.5s highlight loop GIF: >= 800px wide, 12 fps, <= 2.8 MB
    gif_attempts = [
        (860, 484, 64),
        (860, 484, 48),
        (860, 484, 32),
        (800, 450, 48),
        (800, 450, 32),
        (800, 450, 24),
    ]
    for gw, gh, max_colors in gif_attempts:
        subprocess.check_call([
            "ffmpeg", "-y", "-v", "error",
            "-t", f"{GIF_DURATION:.1f}", "-i", str(mp4_path),
            "-vf", f"fps=12,scale={gw}:{gh}:flags=lanczos,palettegen=max_colors={max_colors}:stats_mode=diff",
            str(pal_path),
        ])
        subprocess.check_call([
            "ffmpeg", "-y", "-v", "error",
            "-t", f"{GIF_DURATION:.1f}", "-i", str(mp4_path), "-i", str(pal_path),
            "-lavfi", f"fps=12,scale={gw}:{gh}:flags=lanczos [x]; [x][1:v] paletteuse=dither=none:diff_mode=rectangle",
            str(gif_path),
        ])
        if gif_path.stat().st_size <= GIF_MAX_BYTES:
            print(f"GIF encoded at {gw}x{gh} 12fps ({max_colors} colors): {gif_path.stat().st_size / 1048576:.2f} MB")
            break
    else:
        print(f"Warning: GIF size {gif_path.stat().st_size / 1048576:.2f} MB exceeds 2.8 MB")

    print(f"MP4 encoded: {mp4_path} ({mp4_path.stat().st_size / 1048576:.2f} MB)")


def main():
    payload = load_payload()
    write_launch_html(payload)

    work_dir = Path(tempfile.mkdtemp(prefix="edgewafer_render_"))
    frames_dir = work_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    raw_wav = work_dir / "audio_raw.wav"

    try:
        generate_audio(raw_wav)
        capture_frames(frames_dir)
        encode_media(frames_dir, raw_wav)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
