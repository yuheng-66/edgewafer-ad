# EdgeWafer-AD — Full Benchmark Tables

All measurements were collected on Google Colab Tesla T4 (`MixedWM38`, `38,015` wafers; `WM-811K`, `172,950` labeled wafers). Raw JSON outputs live in [`results/results.json`](../results/results.json) and [`results/v2_ablation.json`](../results/v2_ablation.json).

---

## 1. Backbone Comparison (MixedWM38 ID Test, `n = 3,153`)

| Backbone | Parameters | Train Time (T4, 12 ep) | Val Macro-F1 | ID Test Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| **ResNet-18** | 11.18M | 40.4 s | **0.9873** | **0.9715** |
| **ConvNeXt-Atto** | **3.38M** | 49.0 s | 0.9829 | 0.9618 |

## 2. Track A — Edge ONNX Runtime Quantization (2-Thread CPU)

| ONNX Variant | Model Size | Latency | Throughput | Raw Macro-F1 | Calibrated Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **FP32 Baseline** | 42.64 MB | 8.435 ms | 118.6 wafers/s | 0.9715 | 0.9715 |
| **Mixed-Precision INT8** *(stem + layer4.1 + fc FP32)* | 24.25 MB | 3.597 ms (2.34×) | 278.0 wafers/s | 0.9714 | 0.9738 |
| **Static QDQ INT8 + Threshold Calibration** | **10.72 MB (-74.9%)** | **2.252 ms (3.75×)** | **444.0 wafers/s** | 0.9713 | **0.9740** |

## 3. Track B — Unseen 3+/4-Mix OOD Detection (`17,000` Unseen Wafers)

| OOD Scoring Function | AUROC ↑ | FPR@95TPR ↓ | ID Mean → OOD Mean |
| --- | ---: | ---: | ---: |
| Joint Energy Score *(naive multi-class transfer)* | 0.5416 | 80.9% | 14.92 → 16.24 |
| Naive MSP (`1 - max p`) | 0.7414 | 71.4% | 0.051 → 0.001 |
| Binary Entropy Sum | 0.8364 | 60.3% | 0.126 → 0.453 |
| **Expected Defect Multiplicity (`Σ sigmoid(z_c)`)** | **0.9795** | **14.2%** | **1.58 → 2.59** |

- Temperature scaling (`T = 0.836`) reduces ID Expected Calibration Error (ECE) by **33%** (`0.00239 → 0.00160`).

## 4. Multi-Seed Reproducibility (MixedWM38, Seeds `42 / 123 / 2026`)

| Metric | Mean ± Std | Seed 42 | Seed 123 | Seed 2026 |
| --- | ---: | ---: | ---: | ---: |
| **ID Macro-F1** | **0.9757 ± 0.0045** | 0.9707 | 0.9792 | 0.9773 |
| **ID Exact-Match Accuracy** | **0.9745 ± 0.0021** | 0.9756 | 0.9759 | 0.9721 |
| **ONNX Static INT8 Macro-F1** | **0.9747 ± 0.0058** | 0.9681 | 0.9789 | 0.9771 |
| **Unseen OOD AUROC (Multiplicity)** | **0.9755 ± 0.0027** | 0.9785 | 0.9733 | 0.9746 |
| **Unseen OOD FPR@95TPR** | **15.7% ± 1.8%** | 13.7% | 17.3% | 16.1% |

## 5. Real-World WM-811K Lot-Aware Leakage Ablation (`172,950` Wafers, `10,762` Lots)

| Split Strategy | Cross-Split Lot Overlap | Accuracy | All-9 Macro-F1 | Defect-8 Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Naive Stratified Random Split | **5,873 lots (leaked)** | 93.80% | 0.8688 | 0.8563 |
| **Lot-Aware GroupSplit** *(zero leakage)* | **0 lots** | **93.61%** | **0.8578** | **0.8438** |
