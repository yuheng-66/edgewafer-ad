# EdgeWafer-AD

> **Real-time semiconductor wafer compound-defect inspection, CPU ONNX INT8 compression (`444 wafers/s`), and unseen-compound OOD detection on MixedWM38 & WM-811K.**

![CI](https://github.com/yuheng-66/edgewafer-ad/actions/workflows/ci.yml/badge.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18%20%7C%20ConvNeXt--Atto-EE4C2C)
![ONNX INT8](https://img.shields.io/badge/CPU%20INT8-3.75x%20%7C%20444%20wafers%2Fs-005CED)
![OOD AUROC](https://img.shields.io/badge/Unseen%20OOD%20AUROC-0.9795-10B981)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

<p align="center">
  <img src="demo/edgewafer-demo.gif" width="800" alt="EdgeWafer-AD semiconductor cleanroom demo: laser scan, overlapping defect detection, OOD alarm, and 444 wafers/s CPU INT8 speed race">
</p>

<p align="center">
  <strong><a href="https://yuheng-66.github.io/edgewafer-ad/">Live Wafer &amp; Grad-CAM Inspector</a></strong>
  &nbsp;·&nbsp;
  <strong><a href="https://yuheng-66.github.io/edgewafer-ad/launch.html">60fps Launch Player</a></strong>
  &nbsp;·&nbsp;
  <strong><a href="demo/edgewafer-demo.mp4">27s Launch Film (MP4)</a></strong>
  &nbsp;·&nbsp;
  <strong><a href="docs/BENCHMARKS.md">Full Benchmarks</a></strong>
</p>

---

## What It Solves

- **Overlapping Compound Defects**: Multi-label classification across 8 defect types on `52×52` wafer maps with Grad-CAM spatial attribution.
- **Unseen Fab Anomalies (OOD)**: Flags never-before-seen `3-Mix` / `4-Mix` defect combinations via Expected Defect Multiplicity (`Σ sigmoid(z_c)`), cutting false alarms by **57 percentage points** vs. naive MSP.
- **GPU-Free Edge Deployment**: Static QDQ INT8 quantization with validation threshold calibration runs at **444 wafers/s** on a 2-thread CPU (`10.72 MB`, `3.75×` faster than FP32) with zero Macro-F1 loss.
- **Leakage-Free Production Evaluation**: Validates on real **WM-811K** fab data (`172,950` wafers) using Lot-Aware GroupSplit (`0` overlapping lots vs. `5,873` leaked lots in naive random splits).

---

## Key Measured Results

| Track / Experiment | Metric | Measured Result |
| --- | --- | --- |
| **Classification (MixedWM38, 3 Seeds)** | ID Macro-F1 / Exact-Match | **0.9757 ± 0.0045** / **0.9745 ± 0.0021** |
| **Edge Quantization (Static QDQ INT8)** | Size / Latency / Throughput / Calibrated F1 | **10.72 MB (-74.9%)** · **2.25 ms (3.75×)** · **444 wafers/s** · **0.9740** |
| **Unseen OOD (`17,000` 3+/4-Mix Wafers)** | AUROC / FPR@95TPR (vs. MSP `71.4%`) | **0.9795** / **14.2%** (`T=0.836` lowers ECE by 33%) |
| **Real Fab WM-811K (`10,762` Lots)** | Lot-Aware Zero-Leakage All-9 / Defect-8 F1 | **0.8578** / **0.8438** (naive split inflates by `+1.25 pt`) |

Full per-seed tables, backbone comparisons (`ResNet-18` vs. `ConvNeXt-Atto`), and raw JSON artifacts: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`results/results.json`](results/results.json) · [`results/v2_ablation.json`](results/v2_ablation.json).

---

## Quick Start

```bash
# 1. Verify benchmark invariants & split integrity locally (no GPU needed)
make test

# 2. Open the interactive Wafer & Grad-CAM Inspector locally
make demo

# 3. Reproduce full training, ONNX INT8 quantization, and OOD benchmarks (Colab T4, ~2.5 min)
python3 scripts/run_colab_benchmark.py
python3 scripts/run_v2_ablation_colab.py
```

---

## License

Released under the [MIT License](LICENSE).
