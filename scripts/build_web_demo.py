#!/usr/bin/env python3
"""Generate standalone interactive GitHub Pages viewer (docs/index.html) from results/results.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>EdgeWafer-AD — Interactive Wafer Defect, Quantization & OOD Inspector</title>
<style>
  :root {{
    --bg: #0b0f17; --card: #131926; --border: #263147;
    --text: #f1f5f9; --muted: #94a3b8;
    --cyan: #38bdf8; --emerald: #34d399; --amber: #fbbf24; --rose: #fb7185;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px; }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 18px; }}
  @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }}
  .card h2 {{ margin: 0 0 12px; font-size: 16px; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .pill {{ background: #1e293b; color: var(--text); border: 1px solid var(--border); border-radius: 999px; padding: 6px 12px; font-size: 12px; cursor: pointer; }}
  .pill.active {{ background: rgba(56,189,248,0.16); border-color: var(--cyan); color: var(--cyan); font-weight: 600; }}
  .pill.ood {{ border-color: rgba(251,113,133,0.5); }}
  .canvases {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }}
  .cbox {{ text-align: center; }}
  canvas {{ width: 100%; max-width: 260px; aspect-ratio: 1; border-radius: 10px; border: 1px solid var(--border); image-rendering: pixelated; background: #0d121c; }}
  .cap {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .slider-row {{ display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--muted); margin-bottom: 14px; }}
  input[type=range] {{ flex: 1; accent-color: var(--cyan); }}
  .meta {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; font-size: 13px; padding: 10px 12px; background: #0e1420; border-radius: 10px; border: 1px solid var(--border); margin-bottom: 14px; }}
  .badge {{ font-size: 11px; font-weight: 600; padding: 3px 10px; border-radius: 999px; }}
  .badge.id {{ background: rgba(52,211,153,0.14); color: var(--emerald); border: 1px solid var(--emerald); }}
  .badge.ood {{ background: rgba(251,113,133,0.14); color: var(--rose); border: 1px solid var(--rose); }}
  .bars {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px 16px; }}
  .bar-row {{ font-size: 12px; }}
  .bar-lbl {{ display: flex; justify-content: space-between; margin-bottom: 3px; color: var(--muted); }}
  .track {{ height: 8px; background: #1e293b; border-radius: 4px; overflow: hidden; }}
  .fill {{ height: 100%; border-radius: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
  th, td {{ text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; }}
  .hi {{ color: var(--emerald); font-weight: 600; }}
  .stack {{ display: flex; flex-direction: column; gap: 18px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>EdgeWafer-AD — Live Wafer Defect, INT8 &amp; OOD Inspector</h1>
      <div class="sub">Real Colab Tesla T4 Benchmark on MixedWM38 (38,015 wafers: 15,761 train / 3,153 ID test / 17,000 unseen 3+/4-mix OOD)</div>
    </div>
    <div class="sub">ResNet-18 (11.2M) &amp; ConvNeXt-Atto (3.4M)</div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>1. Real Wafer Map &amp; ResNet-18 Grad-CAM Inspector</h2>
      <div class="pills" id="pills"></div>
      <div class="slider-row">
        <span>Grad-CAM Overlay Opacity</span>
        <input type="range" id="alpha" min="0" max="100" value="80" />
        <span id="alphaVal">80%</span>
      </div>
      <div class="canvases">
        <div class="cbox"><canvas id="cRaw" width="260" height="260"></canvas><div class="cap">Raw 52×52 Wafer (Blue=Pass, Red=Fail)</div></div>
        <div class="cbox"><canvas id="cCam" width="260" height="260"></canvas><div class="cap">Grad-CAM Attribution Overlay</div></div>
      </div>
      <div class="meta" id="meta"></div>
      <div class="bars" id="probBars"></div>
    </div>

    <div class="stack">
      <div class="card">
        <h2>2. Track A — ONNX Runtime CPU Quantization</h2>
        <div class="sub" style="margin-bottom:8px;">Single-wafer inline inspection latency (2 CPU threads) · 3.75× speedup &amp; -74.9% size</div>
        <table id="tQuant"></table>
      </div>
      <div class="card">
        <h2>3. Track B — Unseen 3+/4-Mix Compound OOD Detection</h2>
        <div class="sub" id="calSub" style="margin-bottom:8px;"></div>
        <table id="tOod"></table>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = {json.dumps(DATA, separators=(",", ":"))};
let current = 2;

function heat(v) {{
  v = Math.max(0, Math.min(1, v));
  if (v < 0.33) {{ const t = v / 0.33; return [15 + 30*t, 35 + 160*t, 90 + 150*t]; }}
  if (v < 0.66) {{ const t = (v - 0.33) / 0.33; return [45 + 210*t, 195 + 30*t, 240 - 190*t]; }}
  const t = (v - 0.66) / 0.34; return [255, 225 - 165*t, 50 - 30*t];
}}

function drawWafer(canvas, wafer, cam, alpha) {{
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#0d121c"; ctx.fillRect(0, 0, 260, 260);
  const cell = 5;
  for (let r = 0; r < 52; r++) {{
    for (let c = 0; c < 52; c++) {{
      const v = wafer[r][c];
      if (v === 0) continue;
      let col = v === 1 ? [30, 58, 95] : [244, 63, 94];
      if (cam && alpha > 0) {{
        const gv = cam[r][c];
        const hc = heat(gv);
        const b = alpha * Math.min(1, gv * 1.15);
        col = [col[0]*(1-b)+hc[0]*b, col[1]*(1-b)+hc[1]*b, col[2]*(1-b)+hc[2]*b];
      }}
      ctx.fillStyle = `rgb(${{col[0]|0}},${{col[1]|0}},${{col[2]|0}})`;
      ctx.fillRect(c * cell, r * cell, cell, cell);
    }}
  }}
}}

function renderSample() {{
  const s = DATA.samples[current];
  const a = Number(document.getElementById("alpha").value) / 100;
  document.getElementById("alphaVal").textContent = Math.round(a * 100) + "%";
  drawWafer(document.getElementById("cRaw"), s.wafer, null, 0);
  drawWafer(document.getElementById("cCam"), s.wafer, s.gradcam, a);

  const mult = Object.values(s.probs).reduce((acc, x) => acc + x, 0);
  document.getElementById("meta").innerHTML = `
    <div><strong>GT:</strong> ${{s.true_labels.join(" + ")}} &nbsp;|&nbsp; <strong>Pred:</strong> ${{s.pred_labels.join(" + ")}}</div>
    <div><strong>Multiplicity:</strong> ${{mult.toFixed(2)}} &nbsp; <span class="badge ${{s.is_ood ? 'ood' : 'id'}}">${{s.is_ood ? 'OOD ALERT' : 'IN-DIST'}}</span></div>
  `;
  const bars = document.getElementById("probBars");
  bars.innerHTML = Object.entries(s.probs).map(([k, p]) => `
    <div class="bar-row">
      <div class="bar-lbl"><span style="color:${{p>=0.5?'#f1f5f9':'#94a3b8'}}">${{k}}</span><span>${{(p*100).toFixed(1)}}%</span></div>
      <div class="track"><div class="fill" style="width:${{(p*100).toFixed(1)}}%;background:${{s.is_ood && p>=0.5 ? '#fb7185' : (p>=0.5 ? '#38bdf8' : '#475569')}}"></div></div>
    </div>
  `).join("");

  document.querySelectorAll(".pill").forEach((el, i) => el.classList.toggle("active", i === current));
}}

function init() {{
  const pills = document.getElementById("pills");
  DATA.samples.forEach((s, i) => {{
    const b = document.createElement("button");
    b.className = "pill" + (s.is_ood ? " ood" : "");
    b.textContent = s.title;
    b.onclick = () => {{ current = i; renderSample(); }};
    pills.appendChild(b);
  }});
  document.getElementById("alpha").oninput = renderSample;

  const qa = DATA.track_a_quantization;
  document.getElementById("tQuant").innerHTML = `
    <tr><th>Variant</th><th>Size</th><th>Latency</th><th>Throughput</th><th>Macro-F1</th></tr>
    <tr><td>FP32 Baseline</td><td>${{qa.fp32.size_mb}} MB</td><td>${{qa.fp32.latency_ms}} ms</td><td>${{qa.fp32.throughput_wps}} w/s</td><td>${{qa.fp32.macro_f1}}</td></tr>
    <tr><td>Mixed-Prec INT8</td><td>${{qa.mixed_precision_int8.size_mb}} MB</td><td>${{qa.mixed_precision_int8.latency_ms}} ms</td><td>${{qa.mixed_precision_int8.throughput_wps}} w/s</td><td>${{qa.mixed_precision_int8.calibrated_macro_f1}}</td></tr>
    <tr class="hi"><td>Static INT8 + Cal</td><td>${{qa.static_int8.size_mb}} MB</td><td>${{qa.static_int8.latency_ms}} ms</td><td>${{qa.static_int8.throughput_wps}} w/s</td><td>${{qa.static_int8.calibrated_macro_f1}}</td></tr>
  `;

  const tb = DATA.track_b_ood;
  document.getElementById("calSub").textContent = `17,000 unseen 3+/4-mix wafers · Temp Scaling T=${{tb.temperature}} (ID ECE ${{tb.ece_raw}} → ${{tb.ece_calibrated}})`;
  const m = tb.methods;
  const order = ["Joint Energy Score", "Naive MSP (1 - max p)", "Binary Entropy Sum", "Expected Defect Multiplicity"];
  document.getElementById("tOod").innerHTML = `
    <tr><th>OOD Score</th><th>AUROC</th><th>FPR@95TPR</th><th>ID → OOD Mean</th></tr>
    ${{order.map((k, idx) => `<tr class="${{idx===3?'hi':''}}"><td>${{k}}</td><td>${{m[k].auroc.toFixed(4)}}</td><td>${{(m[k].fpr95*100).toFixed(1)}}%</td><td>${{m[k].id_mean}} → ${{m[k].ood_mean}}</td></tr>`).join("")}}
  `;
  renderSample();
}}
init();
</script>
</body>
</html>
"""

out = DOCS / "index.html"
out.write_text(HTML, encoding="utf-8")
print(f"Wrote {out} ({out.stat().st_size // 1024} KB)")
