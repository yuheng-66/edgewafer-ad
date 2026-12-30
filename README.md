# EdgeWafer-AD

> **Semiconductor Wafer Compound Defect Classification, Edge ONNX INT8 Quantization Benchmark, and Unseen-Compound OOD Detection on MixedWM38 (38,015 Wafers).**

![CI](https://github.com/yuheng-66/edgewafer-ad/actions/workflows/ci.yml/badge.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18%20%7C%20ConvNeXt--Atto-EE4C2C)
![ONNX Runtime](https://img.shields.io/badge/Edge-ONNX%20INT8%203.75x%20Speedup-005CED)
![OOD AUROC](https://img.shields.io/badge/Unseen%20OOD%20AUROC-0.9795-10B981)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

<p align="center">
  <img src="demo/edgewafer-demo.gif" width="800" alt="EdgeWafer-AD demo showing real MixedWM38 wafer maps, ResNet-18 Grad-CAM attribution, ONNX INT8 latency speedup, and unseen 3+/4-mix OOD alerts">
</p>

<p align="center">
  <strong><a href="https://yuheng-66.github.io/edgewafer-ad/">🌐 Live Interactive Wafer &amp; Grad-CAM Inspector</a></strong>
  &nbsp;·&nbsp;
  <strong><a href="demo/edgewafer-demo.mp4">▶ Watch 27s Launch Film (1280×720 MP4)</a></strong>
  &nbsp;·&nbsp;
  <strong><a href="https://yuheng-66.github.io/edgewafer-ad/launch.html">🎬 Interactive 60fps Launch Player</a></strong>
  &nbsp;·&nbsp;
  <strong><a href="results/results.json">📊 Raw Measured Benchmark JSON</a></strong>
</p>

---

## Why EdgeWafer-AD?

Most open-source wafer defect repositories stop at FP32 classification accuracy on closed-set labels. In real semiconductor fab inline inspection (IMC / CIM), two production bottlenecks matter far more:

1. **Edge Deployment Compression (Track A)**: How much does Static INT8 quantization degrade minority/compound wafer defect F1, and does sensitivity-aware mixed precision or per-class threshold calibration recover it?
2. **Unseen Compound Anomaly Detection (Track B)**: If a tool drift produces a **never-before-seen 3-defect or 4-defect compound pattern**, do standard OOD scores catch it—or silently misclassify it?

---

## Key Measured Findings (Google Colab Tesla T4, MixedWM38)

All models are trained **strictly on In-Distribution patterns** (`Normal`, `Single`, and `2-Defect Mix`: `15,761` train / `2,101` val / `3,153` ID test) with D4 dihedral symmetry augmentation and class-imbalance `pos_weight`. All **`17,000` high-order compound wafers (`3-Mix` & `4-Mix`)** are held out as **Unseen OOD**.

### 1. Backbone Comparison (ID Test Set, `n = 3,153`)

| Backbone | Parameters | Train Time (T4, 12 ep) | Val Macro-F1 | ID Test Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| **ResNet-18** | 11.18M | 40.4 s | **0.9873** | **0.9715** |
| **ConvNeXt-Atto** | **3.38M** | 49.0 s | 0.9829 | 0.9618 |

### 2. Track A — Edge ONNX Runtime Quantization Benchmark (2-Thread CPU Inline Inspection)

| ONNX Variant | Model Size | Single-Wafer Latency | Throughput | Raw Macro-F1 | Calibrated Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **FP32 Baseline** | 42.64 MB | 8.435 ms | 118.6 wafers/s | 0.9715 | 0.9715 |
| **Mixed-Precision INT8** *(stem + layer4.1 + fc in FP32)* | 24.25 MB | 3.597 ms (2.34×) | 278.0 wafers/s | 0.9714 | 0.9738 |
| **Static QDQ INT8 + Threshold Calibration** | **10.72 MB (-74.9%)** | **2.252 ms (3.75×)** | **444.0 wafers/s** | 0.9713 | **0.9740** |

> **Takeaway**: Because wafer maps are discrete 3-state grids (`blank / pass / fail`), Static QDQ INT8 paired with validation-set per-class threshold calibration achieves a **3.75× speedup** and **4× smaller footprint** with **zero Macro-F1 degradation**, dominating mixed-precision on the latency–accuracy Pareto frontier.

### 3. Track B — Unseen 3+/4-Mix Compound Defect OOD Detection (`17,000` Unseen OOD Wafers)

| OOD Scoring Function | AUROC ↑ | FPR@95TPR ↓ | ID Mean → OOD Mean |
| --- | ---: | ---: | ---: |
| Joint Energy Score *(naive multi-class transfer)* | 0.5416 | 80.9% | 14.92 → 16.24 |
| Naive MSP (`1 - max p`) | 0.7414 | 71.4% | 0.051 → 0.001 |
| Binary Entropy Sum | 0.8364 | 60.3% | 0.126 → 0.453 |
| **Expected Defect Multiplicity (`Σ sigmoid(z_c)`)** | **0.9795** | **14.2%** | **1.58 → 2.59** |

- **Probability Calibration (Temperature Scaling)**: Optimal `T = 0.836` lowers ID Expected Calibration Error (ECE) by **33%** (`0.00239 → 0.00160`).
- **Takeaway**: Naively transferring single-label Energy or MSP OOD scores to multi-label wafer inspection fails badly (`0.54–0.74` AUROC). Using **Expected Defect Multiplicity** cuts FPR@95TPR by **57 percentage points** compared to MSP.

### 4. Multi-Seed Reproducibility (MixedWM38, 3 Seeds: `42 / 123 / 2026`)

| Metric | Mean ± Std (3 Seeds) | Seed 42 | Seed 123 | Seed 2026 |
| --- | ---: | ---: | ---: | ---: |
| **ID Macro-F1** | **0.9757 ± 0.0045** | 0.9707 | 0.9792 | 0.9773 |
| **ID Exact-Match Accuracy** | **0.9745 ± 0.0021** | 0.9756 | 0.9759 | 0.9721 |
| **ONNX Static INT8 Macro-F1** | **0.9747 ± 0.0058** | 0.9681 | 0.9789 | 0.9771 |
| **Unseen OOD AUROC (Multiplicity)** | **0.9755 ± 0.0027** | 0.9785 | 0.9733 | 0.9746 |
| **Unseen OOD FPR@95TPR** | **15.7% ± 1.8%** | 13.7% | 17.3% | 16.1% |

### 5. Real-World WM-811K Lot-Aware Data Leakage Ablation (`LSWMD.pkl`)

Evaluated on raw unaugmented fab wafer maps from **WM-811K** (`172,950` labeled wafers across `10,762` unique manufacturing lots; working set keeps **100% of all `25,519` real defect wafers** + `35,000` normal wafers):

| Split Strategy | Cross-Split Lot Overlap | Accuracy | All-9 Macro-F1 | Defect-8 Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Naive Stratified Random Split | **5,873 lots (leaked)** | 93.80% | 0.8688 | 0.8563 |
| **Lot-Aware GroupSplit** *(zero leakage)* | **0 lots** | **93.61%** | **0.8578** | **0.8438** |

> **Takeaway**: Standard random splits leak **5,873 manufacturing lots** across train and test, inflating real-defect Macro-F1 by **+1.25 points** (`0.8563` vs. `0.8438`). Lot-aware splitting provides the realistic production fab baseline.

---

## Repository Structure

```text
.
├── scripts/
│   ├── run_colab_benchmark.py   # End-to-end MixedWM38 training, ONNX INT8/Mixed quant, OOD & Grad-CAM
│   ├── run_v2_ablation_colab.py # 3-seed reproducibility + real WM-811K Random vs. Lot-Aware GroupSplit
│   ├── render_demo.py           # Generates 1280x720 MP4 & GIF directly from measured results.json
│   └── build_web_demo.py        # Builds standalone interactive HTML inspector (docs/index.html)
├── results/
│   ├── results.json             # Full Track A/B metrics & 8 real wafer + Grad-CAM samples
│   └── v2_ablation.json         # 3-seed Mean ± Std & real WM-811K Lot-Aware ablation results
├── docs/index.html              # GitHub Pages interactive wafer, Grad-CAM & benchmark inspector
├── demo/                        # Rendered MP4 video and auto-playing GIF
├── tests/test_results.py        # Unit tests verifying split integrity, quantization & OOD invariants
├── requirements.txt
└── Makefile
```

---

## Quick Start

```bash
# 1. Verify benchmark invariants locally (no GPU required)
make test

# 2. Open the interactive Wafer & Grad-CAM Inspector locally
make demo

# 3. Reproduce full training + ONNX quantization + OOD benchmark (GPU recommended, ~2.5 min on T4)
pip install -r requirements.txt
make train
```

---

## Limitations & Data Attribution

- Datasets: [MixedWM38](https://github.com/Junliangwangdhu/WaferMap) (`Wafer_Map_Datasets.npz`, Wang et al., IEEE TSM 2020) and [WM-811K / LSWMD](https://huggingface.co/datasets/lslattery/wafer-defect-detection) (`172,950` labeled production wafer maps across `10,762` lots).
- Quantization latency was benchmarked on a 2-thread x86 CPU (`onnxruntime.CPUExecutionProvider`) to simulate edge fab IPC deployment; TensorRT FP16/INT8 GPU benchmarks are left for future work.

## License

Released under the [MIT License](./LICENSE).
