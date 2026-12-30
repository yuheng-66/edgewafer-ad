# EdgeWafer-AD — Full Benchmark Tables

All v1/v2 measurements were collected on Google Colab Tesla T4 (`MixedWM38`, `38,015` wafers; `WM-811K`, `172,950` labeled wafers). v3 paper-grade ablations were collected on Google Colab Tesla T4 (Stages 1–3) and NVIDIA L4 (Stage 4). Raw JSON outputs live in [`results/results.json`](../results/results.json), [`results/v2_ablation.json`](../results/v2_ablation.json), and [`results/v3_paper_ablation.json`](../results/v3_paper_ablation.json).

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

---

## 6. v3 Progressive Ablation on MixedWM38 (`M0–M4`, Seed `42`)

All `17,000` unseen `3-Mix` / `4-Mix` wafers are strictly held out as OOD; temperature `T` and per-class thresholds are fitted on `val` only.

| Stage | Configuration | ID Macro-F1 | Exact-Match | `Near-full` F1 | OOD AUROC ↑ | OOD FPR@95TPR ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `M0` | v2 Baseline (`3-ch` ResNet-18, 12 ep, BCE) | 0.9713 | 0.9784 | 0.8205 | 0.9799 | 13.35% |
| `M1` | + `5-ch` Radial CoordConv (`r, r²`) | 0.9706 | 0.9756 | 0.8205 | 0.9782 | 15.76% |
| `M2` | + Paper Recipe (28 ep, Cosine+Warmup, EMA, ASL) | **0.9892** | **0.9879** | **0.9412** | 0.9854 | 10.91% |
| `M3` | + Wafer-Adapted Stem (`3×3 s=2`, No MaxPool) | 0.9889 | 0.9870 | 0.9412 | 0.9903 | 1.08% |
| **`M4`** | **+ D4 8× TTA + Val Thresholds + Calibrated OOD (`T=0.44`)** | 0.9858 | 0.9873 | 0.9143 | **0.9913** | **0.57%** |

- **Paired Bootstrap (`M4` vs. `M0`, `B = 1,000`)**: `Δ = +0.0147`, 95% CI `[+0.0051, +0.0288]`, one-sided `p = 0.0000`.

## 7. v3 Backbone Pareto Frontier (MixedWM38, Seed `42`, 2-Thread CPU ONNX)

| Backbone | Params | PyTorch D4-TTA F1 | OOD AUROC / FPR95 | INT8 Size | INT8 Latency / Throughput | INT8 Single-Pass F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18` | 11.19M | 0.9820 | 0.9892 / 5.17% | 10.72 MB (-74.9%) | 2.21 ms / **452.3 w/s** (2.25×) | 0.9727 |
| **`resnet18_wafer`** | 11.17M | **0.9858** | **0.9913 / 0.57%** | 10.71 MB (-74.9%) | 5.82 ms / 171.9 w/s (1.95×) | **0.9788** |
| `resnet34` | 21.30M | 0.9832 | 0.9893 / 2.92% | 20.40 MB (-74.9%) | 4.36 ms / 229.4 w/s (3.67×) | 0.9697 |
| `convnext_atto` | **3.38M** | 0.9788 | 0.8941 / 60.23% | **3.53 MB (-72.7%)** | **1.83 ms / 546.7 w/s** | 0.9605 |

- **Speed vs. Accuracy Tradeoff**: Standard `resnet18` achieves **452.3 wafers/s** on T4-VM 2-thread CPU, while `resnet18_wafer` removes the stem MaxPool to preserve `4×4` final feature maps—cutting unseen OOD FPR@95TPR by **9×** (`5.17% → 0.57%`) at `171.9 wafers/s` on T4-VM CPU (`492.8 wafers/s` on L4-VM CPU in Stage 4).

## 8. v3 Multi-Seed Verification (`resnet18_wafer`, MixedWM38, Seeds `42 / 123 / 2026`)

| Metric | Mean ± Std | Seed 42 | Seed 123 | Seed 2026 |
| --- | ---: | ---: | ---: | ---: |
| **Single-Pass ID Macro-F1** | **0.9882 ± 0.0057** | 0.9821 | 0.9892 | 0.9933 |
| **D4 8× TTA ID Macro-F1** | **0.9892 ± 0.0030** | 0.9858 | 0.9904 | 0.9913 |
| **D4 8× TTA Exact-Match Accuracy** | **0.9870 ± 0.0005** | 0.9873 | 0.9873 | 0.9864 |
| **`Near-full` F1** | **0.9470 ± 0.0285** | 0.9143 | 0.9667 | 0.9600 |
| **ONNX Static INT8 Macro-F1** | **0.9843 ± 0.0048** | 0.9788 | 0.9866 | 0.9874 |
| **Unseen OOD AUROC** | **0.9918 ± 0.0005** | 0.9913 | 0.9919 | 0.9922 |
| **Unseen OOD FPR@95TPR** | **0.58% ± 0.02%** | 0.57% | 0.57% | 0.60% |

- **3-Seed Mean Per-Class F1**: `Donut` `1.0000` · `Center` `0.9993` · `Loc` `0.9958` · `Random` `0.9955` · `Scratch` `0.9942` · `Edge-Ring` `0.9920` · `Edge-Loc` `0.9897` · `Near-full` `0.9470`.

## 9. v3 Real-World WM-811K 3-Way Lot-Aware Ablation (`W0–W3`, `60,519` Wafers, `0` Lot Overlap)

Strict 3-Way GroupSplit (`70%` train / `10%` val / `20%` test) with asserted `0` overlapping lots across all three pairs (`train∩val = 0`, `train∩test = 0`, `val∩test = 0`).

| Stage | Configuration | Accuracy | All-9 F1 | Defect-8 F1 | `Scratch` F1 | `Loc` F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `W0` | v2 Baseline (`52×52` nearest, `3-ch`, ResNet-18, 8 ep) | 93.46% | 0.8660 | 0.8535 | 0.5880 | 0.7868 |
| `W1` | + Fail-Preserving `64×64` Resize (MaxPool + Area) | 93.60% | 0.8640 | 0.8508 | 0.5263 | 0.7768 |
| `W2` | + `5-ch` Radial + 28 ep Cosine/EMA + CB-Focal (`γ=2.0`) | 95.53% | 0.9050 | 0.8958 | 0.7935 | 0.8299 |
| `W3` (Seed 42) | + `resnet18_wafer` + D4 8× TTA | 95.62% | 0.9104 | 0.9018 | 0.8138 | 0.8220 |
| **`W3` (3-Seed Mean ± Std)** | **Seeds `42 / 123 / 2026`** | **95.86% ± 0.26%** | **0.9158 ± 0.0047** | **0.9079 ± 0.0054** | **0.8018** | **0.8362** |

- **Paired Bootstrap (`W3` vs. `W0`, Seed 42, `B = 1,000`)**: Defect-8 `Δ = +0.0480`, 95% CI `[+0.0336, +0.0633]`, one-sided `p = 0.0000`.
- **3-Seed Mean Per-Class F1**: `Edge-Ring` `0.9860` · `none` `0.9788` · `Near-full` `0.9648` · `Center` `0.9544` · `Random` `0.9412` · `Edge-Loc` `0.8999` · `Donut` `0.8790` · `Loc` `0.8362` · `Scratch` `0.8018`.
- **`W3` ONNX Static QDQ INT8 (Seed 42, 2-Thread CPU on L4 VM)**: `10.71 MB` (`-74.9%`), `2.029 ms` (**`3.09×`**), **`492.8 wafers/s`**, All-9 F1 `0.9040`, Defect-8 F1 `0.8948` (vs. FP32 `0.8925`).
