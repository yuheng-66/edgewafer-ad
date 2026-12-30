# EdgeWafer-AD

> **Real-time semiconductor wafer compound-defect inspection (`0.9892` 3-seed F1), CPU ONNX INT8 compression (`452–493 wafers/s`), and unseen-compound OOD detection (`0.9918` AUROC / `0.58%` FPR@95TPR) on MixedWM38 & WM-811K.**

![CI](https://github.com/yuheng-66/edgewafer-ad/actions/workflows/ci.yml/badge.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18--Wafer%20%7C%20ConvNeXt--Atto-EE4C2C)
![ONNX INT8](https://img.shields.io/badge/CPU%20INT8-10.71%20MB%20%7C%20up%20to%20493%20wafers%2Fs-005CED)
![OOD AUROC](https://img.shields.io/badge/Unseen%20OOD%20AUROC-0.9918%20%7C%200.58%25%20FPR95-10B981)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

<p align="center">
  <img src="demo/edgewafer-demo.gif" width="800" alt="EdgeWafer-AD semiconductor cleanroom demo: laser scan, overlapping defect detection, OOD alarm, and CPU INT8 speed race">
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

- **Overlapping Compound Defects**: Multi-label inspection across 8 defect types using `5-ch` Radial CoordConv, a MaxPool-free Wafer-Adapted ResNet-18 stem (`resnet18_wafer`), EMA + Asymmetric Loss, and Grad-CAM spatial attribution.
- **Unseen Fab Anomalies (OOD)**: Flags never-seen `3-Mix` / `4-Mix` defect combinations via Calibrated Expected Defect Multiplicity (`Σ sigmoid(z_c / T)`), reaching **0.9918 AUROC** and **0.58% FPR@95TPR** (`-70.8 pt` false alarms vs. naive MSP).
- **GPU-Free Edge Deployment**: Static QDQ INT8 quantization shrinks models by **74.9%** (`10.71 MB`) with explicit speed/accuracy Pareto choices (`resnet18`: **452.3 wafers/s** on T4-VM CPU; `resnet18_wafer`: **171.9 wafers/s** on T4-VM CPU / **492.8 wafers/s** on L4-VM CPU with higher OOD precision).
- **Leakage-Free Production Evaluation**: Strict 3-Way Lot-Aware GroupSplit (`0` overlapping lots across train/val/test) on **WM-811K** (`60,519` working wafers) lifts `Scratch` F1 from `0.5880` to **`0.8018`** and Defect-8 F1 to **`0.9079`** (`+4.80 pt`, `p = 0.0`).

---

## Key Measured Results (v3 Paper Ablation)

| Track / Experiment | Metric | Measured Result |
| --- | --- | --- |
| **MixedWM38 (3 Seeds, `resnet18_wafer`)** | D4-TTA Macro-F1 / Exact-Match / `Near-full` F1 | **0.9892 ± 0.0030** / **0.9870 ± 0.0005** / **0.9470** |
| **Unseen OOD (`17,000` 3+/4-Mix Wafers)** | 3-Seed AUROC / FPR@95TPR (vs. MSP `71.4%`) | **0.9918 ± 0.0005** / **0.58% ± 0.02%** (`p = 0.0` vs. `M0`) |
| **Edge Quantization (Static QDQ INT8)** | Size / 3-Seed INT8 F1 / 2-Thread CPU Speed | **10.71 MB (-74.9%)** · **0.9843 ± 0.0048** · **172–493 wafers/s** |
| **WM-811K 3-Way Lot-Aware (`0` Overlap)** | 3-Seed All-9 / Defect-8 / `Scratch` F1 | **0.9158 ± 0.0047** / **0.9079 ± 0.0054** / **0.8018** (`+4.80 pt`, `p=0`) |

Full v1/v2/v3 progressive ablations, 4-backbone Pareto table, and bootstrap 95% CIs: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`results/v3_paper_ablation.json`](results/v3_paper_ablation.json) · [`results/v2_ablation.json`](results/v2_ablation.json) · [`results/results.json`](results/results.json).

---

## Quick Start

```bash
# 1. Verify benchmark invariants, 0-lot-overlap assertions & bootstrap CIs locally
make test

# 2. Open the interactive Wafer & Grad-CAM Inspector locally
make demo

# 3. Reproduce v3 paper-grade ablations on Google Colab GPU (T4 / L4)
python3 scripts/run_v3_paper_colab.py --stage all
```

---

## License

Released under the [MIT License](LICENSE).
