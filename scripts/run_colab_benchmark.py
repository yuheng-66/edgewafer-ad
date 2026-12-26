#!/usr/bin/env python3
"""
EdgeWafer-AD: End-to-End Semiconductor Wafer Defect Benchmark on MixedWM38
- Track A: ONNX Runtime FP32 vs. Static INT8 vs. Sensitivity-Aware Mixed-Precision Quantization
- Track B: Unseen High-Order Compound Defect OOD Detection (MSP / Energy / Entropy) + Temperature Scaling Calibration
- Visuals: Real wafer samples + Grad-CAM heatmaps exported for interactive web demo
"""

import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

# ---------------------------------------------------------------------------
# 0. Environment & Package Bootstrap
# ---------------------------------------------------------------------------
def ensure_packages():
    pkgs = ["gdown", "timm", "onnx", "onnxruntime", "onnxscript"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[setup] Installing: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q"] + missing
        )

ensure_packages()

import gdown
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
import timm

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("edgewafer_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFECT_NAMES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
]

# ---------------------------------------------------------------------------
# 1. Download & Load Real MixedWM38 Dataset (Wafer_Map_Datasets.npz)
# ---------------------------------------------------------------------------
def load_mixedwm38():
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    npz_path = data_dir / "Wafer_Map_Datasets.npz"
    if not npz_path.exists():
        # Official Junliangwangdhu/WaferMap Google Drive file
        file_id = "1M59pX-lPqL9APBIbp2AKQRTvngeUK8Va"
        dl_path = data_dir / "mixedwm38_download"
        print("[data] Downloading official MixedWM38 from Google Drive...", flush=True)
        gdown.download(id=file_id, output=str(dl_path), quiet=False)
        # Note: .npz files are themselves zip archives containing .npy arrays!
        if zipfile.is_zipfile(dl_path):
            with zipfile.ZipFile(dl_path, "r") as zf:
                names = zf.namelist()
                npz_inside = [n for n in names if n.endswith(".npz")]
                if npz_inside:
                    zf.extract(npz_inside[0], data_dir)
                    extracted = data_dir / npz_inside[0]
                    if extracted != npz_path:
                        extracted.rename(npz_path)
                    dl_path.unlink(missing_ok=True)
                else:
                    # The downloaded file itself is the .npz archive
                    dl_path.rename(npz_path)
        else:
            dl_path.rename(npz_path)

    raw = np.load(npz_path)
    X = raw["arr_0"].astype(np.uint8)  # (N, 52, 52), values in {0, 1, 2}
    Y = raw["arr_1"].astype(np.float32)  # (N, 8), multi-hot
    # Clean any stray pixel values > 2 (documented in MixedWM38)
    X = np.clip(X, 0, 2)
    print(f"[data] Loaded MixedWM38: X={X.shape}, Y={Y.shape}", flush=True)
    return X, Y


class WaferDataset(Dataset):
    def __init__(self, X, Y, augment=False):
        self.X = X
        self.Y = Y
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        wafer = self.X[idx]  # (52, 52) values 0, 1, 2
        if self.augment:
            # D4 dihedral symmetry (4 rotations x optional flip)
            k = np.random.randint(0, 4)
            wafer = np.rot90(wafer, k)
            if np.random.rand() < 0.5:
                wafer = np.fliplr(wafer)
            wafer = np.ascontiguousarray(wafer)
        # 3-channel one-hot encoding: [blank, pass_die, fail_die]
        img = np.stack(
            [(wafer == 0), (wafer == 1), (wafer == 2)], axis=0
        ).astype(np.float32)
        return torch.from_numpy(img), torch.from_numpy(self.Y[idx])


# ---------------------------------------------------------------------------
# 2. Split Strategy: Track B Hold-Out Unseen High-Order Compound Defects (OOD)
# ---------------------------------------------------------------------------
def build_splits(X, Y):
    """
    ID (In-Distribution): 0 (Normal), 1 (Single defect), 2 (2-defect compound)
    OOD (Unseen Compound Defects): >= 3 simultaneous defects (3-mix & 4-mix patterns)
    """
    n_defects = Y.sum(axis=1).astype(int)
    id_idx = np.where(n_defects <= 2)[0]
    ood_idx = np.where(n_defects >= 3)[0]

    rng = np.random.RandomState(SEED)
    rng.shuffle(id_idx)
    n_id = len(id_idx)
    n_train = int(0.75 * n_id)
    n_val = int(0.10 * n_id)

    train_idx = id_idx[:n_train]
    val_idx = id_idx[n_train : n_train + n_val]
    test_id_idx = id_idx[n_train + n_val :]

    print(
        f"[split] ID train={len(train_idx)}, val={len(val_idx)}, test_id={len(test_id_idx)} | "
        f"Unseen OOD (3+/4-mix)={len(ood_idx)}",
        flush=True,
    )
    return train_idx, val_idx, test_id_idx, ood_idx


# ---------------------------------------------------------------------------
# 3. Model Training (ResNet-18 & ConvNeXt-Atto/Tiny)
# ---------------------------------------------------------------------------
class WaferClassifier(nn.Module):
    def __init__(self, arch="resnet18", num_classes=8):
        super().__init__()
        self.arch = arch
        self.backbone = timm.create_model(
            arch, pretrained=False, in_chans=3, num_classes=num_classes
        )

    def forward(self, x):
        return self.backbone(x)


def evaluate_multilabel(logits, targets, thresholds=None):
    probs = 1.0 / (1.0 + np.exp(-logits))
    if thresholds is None:
        thresholds = np.full(targets.shape[1], 0.5)
    preds = (probs >= thresholds[None, :]).astype(int)
    per_class_f1 = {}
    f1s = []
    for i, name in enumerate(DEFECT_NAMES):
        f1 = f1_score(targets[:, i], preds[:, i], zero_division=0)
        per_class_f1[name] = round(float(f1), 4)
        f1s.append(f1)
    macro_f1 = float(np.mean(f1s))
    exact_match = float(np.mean(np.all(preds == targets.astype(int), axis=1)))
    return {
        "macro_f1": round(macro_f1, 4),
        "exact_match": round(exact_match, 4),
        "per_class_f1": per_class_f1,
    }


def optimize_thresholds(val_logits, val_targets):
    probs = 1.0 / (1.0 + np.exp(-val_logits))
    best_th = np.full(val_targets.shape[1], 0.5)
    for c in range(val_targets.shape[1]):
        best_f1 = -1.0
        for th in np.linspace(0.20, 0.80, 25):
            f1 = f1_score(val_targets[:, c], (probs[:, c] >= th).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_th[c] = th
    return best_th


@torch.no_grad()
def predict_logits(model, loader):
    model.eval()
    all_logits, all_targets = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        out = model(xb)
        all_logits.append(out.cpu().numpy())
        all_targets.append(yb.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


def train_model(arch, train_loader, val_loader, epochs=12, lr=1.5e-3):
    print(f"\n[train] Starting {arch} on {DEVICE} for {epochs} epochs...", flush=True)
    model = WaferClassifier(arch=arch, num_classes=8).to(DEVICE)
    # Compute pos_weight for class imbalance (especially Near-full)
    y_all = train_loader.dataset.Y
    pos = np.clip(y_all.sum(axis=0), 1.0, None)
    neg = len(y_all) - pos
    pos_weight = torch.tensor(np.clip(neg / pos, 1.0, 15.0), dtype=torch.float32, device=DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_f1 = -1.0
    best_state = None
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            n_batches += 1
        scheduler.step()

        val_logits, val_targets = predict_logits(model, val_loader)
        metrics = evaluate_multilabel(val_logits, val_targets)
        avg_loss = loss_sum / max(n_batches, 1)
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), "val_macro_f1": metrics["macro_f1"], "val_exact": metrics["exact_match"]})
        print(
            f"  [{arch}] ep {ep:02d}/{epochs} | loss={avg_loss:.4f} | val_macro_f1={metrics['macro_f1']:.4f} | exact={metrics['exact_match']:.4f}",
            flush=True,
        )
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[train] {arch} finished in {elapsed:.1f}s | best val_macro_f1={best_f1:.4f} | params={param_count:,}", flush=True)
    return model, history, round(elapsed, 1), param_count


# ---------------------------------------------------------------------------
# 4. Track A: ONNX Export, Static INT8, Sensitivity-Aware Mixed-Precision
# ---------------------------------------------------------------------------
class WaferCalibrationReader(CalibrationDataReader):
    def __init__(self, X_cal, input_name="input"):
        self.X_cal = X_cal
        self.input_name = input_name
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.X_cal):
            return None
        wafer = self.X_cal[self.idx]
        self.idx += 1
        img = np.stack([(wafer == 0), (wafer == 1), (wafer == 2)], axis=0).astype(np.float32)
        return {self.input_name: img[None, :, :, :]}


def run_ort_eval(onnx_path, X_test, Y_test, thresholds=None, bench_runs=250):
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    # Evaluate accuracy in batches
    batch_size = 128
    logits_list = []
    for start in range(0, len(X_test), batch_size):
        chunk = X_test[start : start + batch_size]
        imgs = np.stack([(chunk == 0), (chunk == 1), (chunk == 2)], axis=1).astype(np.float32)
        out = sess.run(None, {inp_name: imgs})[0]
        logits_list.append(out)
    logits = np.concatenate(logits_list, axis=0)
    metrics_default = evaluate_multilabel(logits, Y_test)
    metrics_cal = evaluate_multilabel(logits, Y_test, thresholds=thresholds) if thresholds is not None else metrics_default

    # Single-wafer CPU latency benchmark (edge fab inline inspection scenario)
    sample = np.stack([(X_test[0] == 0), (X_test[0] == 1), (X_test[0] == 2)], axis=0).astype(np.float32)[None, ...]
    for _ in range(20):
        sess.run(None, {inp_name: sample})
    t0 = time.perf_counter()
    for _ in range(bench_runs):
        sess.run(None, {inp_name: sample})
    dt = (time.perf_counter() - t0) / bench_runs
    size_mb = Path(onnx_path).stat().st_size / (1024 * 1024)

    return {
        "size_mb": round(size_mb, 2),
        "latency_ms": round(dt * 1000.0, 3),
        "throughput_wps": round(1.0 / dt, 1),
        "macro_f1": metrics_default["macro_f1"],
        "exact_match": metrics_default["exact_match"],
        "calibrated_macro_f1": metrics_cal["macro_f1"],
        "calibrated_exact_match": metrics_cal["exact_match"],
        "per_class_f1": metrics_default["per_class_f1"],
        "calibrated_per_class_f1": metrics_cal["per_class_f1"],
    }, logits


def run_track_a_quantization(model, X_cal, X_val, Y_val, X_test, Y_test):
    print("\n[Track A] Exporting ONNX FP32 -> Static INT8 -> Sensitivity-Aware Mixed-Precision...", flush=True)
    model_cpu = model.cpu().eval()
    fp32_path = OUT_DIR / "wafer_resnet18_fp32.onnx"
    int8_path = OUT_DIR / "wafer_resnet18_int8.onnx"
    mixed_path = OUT_DIR / "wafer_resnet18_mixed_int8.onnx"

    dummy = torch.randn(1, 3, 52, 52)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(fp32_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Find first Conv and final Gemm/MatMul/Linear nodes (most sensitive to INT8 quantization)
    m_onnx = onnx.load(str(fp32_path))
    conv_nodes = [n.name for n in m_onnx.graph.node if n.op_type == "Conv"]
    head_nodes = [n.name for n in m_onnx.graph.node if n.op_type in ("Gemm", "MatMul")]
    sensitive_nodes = []
    if conv_nodes:
        sensitive_nodes.append(conv_nodes[0])  # stem conv
        if len(conv_nodes) > 2:
            sensitive_nodes.extend(conv_nodes[-2:])  # final residual block convs
    sensitive_nodes.extend(head_nodes)
    sensitive_nodes = list(dict.fromkeys(sensitive_nodes))
    print(f"[Track A] Keeping sensitive layers in FP32: {sensitive_nodes}", flush=True)

    # Full Static INT8
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=WaferCalibrationReader(X_cal),
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )

    # Sensitivity-Aware Mixed-Precision INT8 (exclude stem + final convs + classifier head)
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(mixed_path),
        calibration_data_reader=WaferCalibrationReader(X_cal),
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        nodes_to_exclude=sensitive_nodes,
    )

    # Optimize per-class thresholds on val set for INT8 & Mixed-Precision
    _, int8_val_logits = run_ort_eval(int8_path, X_val, Y_val, bench_runs=10)
    int8_th = optimize_thresholds(int8_val_logits, Y_val)
    _, mixed_val_logits = run_ort_eval(mixed_path, X_val, Y_val, bench_runs=10)
    mixed_th = optimize_thresholds(mixed_val_logits, Y_val)

    fp32_res, fp32_logits = run_ort_eval(fp32_path, X_test, Y_test)
    int8_res, _ = run_ort_eval(int8_path, X_test, Y_test, thresholds=int8_th)
    mixed_res, _ = run_ort_eval(mixed_path, X_test, Y_test, thresholds=mixed_th)

    print(f"  FP32       : {fp32_res['size_mb']} MB | {fp32_res['latency_ms']} ms | {fp32_res['throughput_wps']} w/s | Macro-F1={fp32_res['macro_f1']}", flush=True)
    print(f"  Static INT8: {int8_res['size_mb']} MB | {int8_res['latency_ms']} ms | {int8_res['throughput_wps']} w/s | Macro-F1={int8_res['macro_f1']} (cal={int8_res['calibrated_macro_f1']})", flush=True)
    print(f"  Mixed INT8 : {mixed_res['size_mb']} MB | {mixed_res['latency_ms']} ms | {mixed_res['throughput_wps']} w/s | Macro-F1={mixed_res['macro_f1']} (cal={mixed_res['calibrated_macro_f1']})", flush=True)

    return {
        "fp32": fp32_res,
        "static_int8": int8_res,
        "mixed_precision_int8": mixed_res,
        "sensitive_nodes_excluded": sensitive_nodes,
    }


# ---------------------------------------------------------------------------
# 5. Track B: Unseen Compound Defect OOD Detection + Temperature Scaling ECE
# ---------------------------------------------------------------------------
def compute_ece_multilabel(probs, targets, n_bins=15):
    p = probs.reshape(-1)
    y = targets.reshape(-1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(y[mask]) - np.mean(p[mask]))
    return float(ece)


def fit_temperature(val_logits, val_targets):
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    targets_t = torch.tensor(val_targets, dtype=torch.float32)
    log_temp = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.2, 5.0)
        loss = F.binary_cross_entropy_with_logits(logits_t / temp, targets_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.2, 5.0).item())


def fpr_at_95_tpr(y_true_ood, scores_higher_is_ood):
    fpr, tpr, _ = roc_curve(y_true_ood, scores_higher_is_ood)
    idx = np.searchsorted(tpr, 0.95)
    idx = min(idx, len(fpr) - 1)
    return float(fpr[idx])


def run_track_b_ood(val_logits, val_targets, id_logits, id_targets, ood_logits, ood_targets):
    print("\n[Track B] Running Unseen Compound Defect (3+/4-mix) OOD Detection & Calibration...", flush=True)
    T = fit_temperature(val_logits, val_targets)

    id_probs_raw = 1.0 / (1.0 + np.exp(-id_logits))
    id_probs_cal = 1.0 / (1.0 + np.exp(-(id_logits / T)))
    ece_raw = compute_ece_multilabel(id_probs_raw, id_targets)
    ece_cal = compute_ece_multilabel(id_probs_cal, ood_targets[:0]) if False else compute_ece_multilabel(id_probs_cal, id_targets)

    # OOD scoring functions (higher = more likely to be unseen high-order compound defect)
    # 1) Multi-label Joint Energy (sum of softplus(logit_c) = expected defect log-evidence)
    # 2) Predictive Binary Entropy sum across 8 defect heads
    # 3) Multi-label MSP (1 - max prob) -- classic naive baseline that fails on multi-label OOD!
    def scores_from_logits(logits):
        probs = 1.0 / (1.0 + np.exp(-logits))
        eps = 1e-7
        ent = -(probs * np.log(probs + eps) + (1 - probs) * np.log(1 - probs + eps)).sum(axis=1)
        joint_energy = np.log1p(np.exp(np.clip(logits, -20, 20))).sum(axis=1)
        naive_msp = 1.0 - probs.max(axis=1)
        active_count_score = probs.sum(axis=1)
        return {
            "Naive MSP (1 - max p)": naive_msp,
            "Binary Entropy Sum": ent,
            "Joint Energy Score": joint_energy,
            "Expected Defect Multiplicity": active_count_score,
        }

    s_id = scores_from_logits(id_logits)
    s_ood = scores_from_logits(ood_logits)
    y_ood = np.concatenate([np.zeros(len(id_logits)), np.ones(len(ood_logits))])

    ood_methods = {}
    for name in s_id:
        combined = np.concatenate([s_id[name], s_ood[name]])
        auroc = float(roc_auc_score(y_ood, combined))
        fpr95 = fpr_at_95_tpr(y_ood, combined)
        ood_methods[name] = {
            "auroc": round(auroc, 4),
            "fpr95": round(fpr95, 4),
            "id_mean": round(float(np.mean(s_id[name])), 3),
            "ood_mean": round(float(np.mean(s_ood[name])), 3),
        }
        print(f"  [OOD] {name:30s} | AUROC={auroc:.4f} | FPR@95TPR={fpr95:.4f}", flush=True)

    # Histogram for Joint Energy Score (for interactive web visualization)
    all_e = np.concatenate([s_id["Joint Energy Score"], s_ood["Joint Energy Score"]])
    lo, hi = float(np.percentile(all_e, 1)), float(np.percentile(all_e, 99))
    bins = np.linspace(lo, hi, 21)
    id_hist, _ = np.histogram(s_id["Joint Energy Score"], bins=bins, density=True)
    ood_hist, _ = np.histogram(s_ood["Joint Energy Score"], bins=bins, density=True)

    print(f"  [Calibration] Optimal T={T:.3f} | ID ECE raw={ece_raw:.5f} -> temp-scaled={ece_cal:.5f}", flush=True)
    return {
        "temperature": round(T, 3),
        "ece_raw": round(ece_raw, 5),
        "ece_calibrated": round(ece_cal, 5),
        "id_count": int(len(id_logits)),
        "ood_count": int(len(ood_logits)),
        "methods": ood_methods,
        "energy_hist": {
            "bin_centers": [round(float(0.5 * (bins[i] + bins[i + 1])), 2) for i in range(len(bins) - 1)],
            "id_density": [round(float(v), 4) for v in id_hist],
            "ood_density": [round(float(v), 4) for v in ood_hist],
        },
    }


# ---------------------------------------------------------------------------
# 6. Grad-CAM Sample Extraction for Interactive Web Demo
# ---------------------------------------------------------------------------
def extract_gradcam_samples(model, X_test, Y_test, X_ood, Y_ood):
    model = model.to(DEVICE).eval()
    # Hook last conv layer of resnet18
    target_layer = model.backbone.layer4[-1].conv2
    activations, gradients = [], []

    def fwd_hook(_, __, out):
        activations.append(out.detach())

    def bwd_hook(_, __, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    # Pick 6 diverse ID samples (Normal, Center, Donut, Edge-Ring, Scratch, 2-mix) + 2 OOD samples (3-mix, 4-mix)
    chosen = []
    # Normal
    normal_i = np.where(Y_test.sum(axis=1) == 0)[0]
    if len(normal_i):
        chosen.append(("Normal (ID)", X_test[normal_i[0]], Y_test[normal_i[0]], False))
    # Single defects
    for c_idx, cname in [(0, "Center"), (1, "Donut"), (3, "Edge-Ring"), (7, "Scratch")]:
        matches = np.where((Y_test[:, c_idx] == 1) & (Y_test.sum(axis=1) == 1))[0]
        if len(matches):
            chosen.append((f"{cname} (ID)", X_test[matches[0]], Y_test[matches[0]], False))
    # 2-mix compound
    two_mix = np.where(Y_test.sum(axis=1) == 2)[0]
    if len(two_mix):
        chosen.append(("2-Defect Mix (ID)", X_test[two_mix[0]], Y_test[two_mix[0]], False))
    # OOD 3-mix & 4-mix
    three_mix = np.where(Y_ood.sum(axis=1) == 3)[0]
    if len(three_mix):
        chosen.append(("Unseen 3-Mix (OOD)", X_ood[three_mix[0]], Y_ood[three_mix[0]], True))
    four_mix = np.where(Y_ood.sum(axis=1) == 4)[0]
    if len(four_mix):
        chosen.append(("Unseen 4-Mix (OOD)", X_ood[four_mix[0]], Y_ood[four_mix[0]], True))

    samples_out = []
    for title, wafer, label_vec, is_ood in chosen:
        activations.clear()
        gradients.clear()
        img = np.stack([(wafer == 0), (wafer == 1), (wafer == 2)], axis=0).astype(np.float32)
        xt = torch.from_numpy(img[None, ...]).to(DEVICE)
        logits = model(xt)
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()
        top_c = int(np.argmax(probs))
        model.zero_grad()
        logits[0, top_c].backward()

        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]  # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0, keepdim=True).unsqueeze(0))
        cam = F.interpolate(cam, size=(52, 52), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        # Mask out blank background outside wafer circle
        cam = cam * (wafer > 0)

        joint_energy = float(np.log1p(np.exp(np.clip(logits[0].detach().cpu().numpy(), -20, 20))).sum())
        true_labels = [DEFECT_NAMES[i] for i, v in enumerate(label_vec) if v > 0.5] or ["Normal"]
        pred_labels = [DEFECT_NAMES[i] for i, v in enumerate(probs) if v >= 0.5] or ["Normal"]

        samples_out.append({
            "title": title,
            "is_ood": is_ood,
            "true_labels": true_labels,
            "pred_labels": pred_labels,
            "probs": {DEFECT_NAMES[i]: round(float(probs[i]), 4) for i in range(8)},
            "joint_energy": round(joint_energy, 2),
            "wafer": wafer.tolist(),
            "gradcam": np.round(cam, 3).tolist(),
        })

    h1.remove()
    h2.remove()
    return samples_out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_total = time.perf_counter()
    print(f"[EdgeWafer-AD] Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'})", flush=True)
    X, Y = load_mixedwm38()
    train_idx, val_idx, test_id_idx, ood_idx = build_splits(X, Y)

    train_loader = DataLoader(WaferDataset(X[train_idx], Y[train_idx], augment=True), batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(WaferDataset(X[val_idx], Y[val_idx], augment=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    test_id_loader = DataLoader(WaferDataset(X[test_id_idx], Y[test_id_idx], augment=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    ood_loader = DataLoader(WaferDataset(X[ood_idx], Y[ood_idx], augment=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    # Train Backbone 1: ResNet-18 (Primary for ONNX Quantization + OOD + Grad-CAM)
    resnet, res_hist, res_time, res_params = train_model("resnet18", train_loader, val_loader, epochs=12, lr=1.5e-3)
    res_val_logits, res_val_y = predict_logits(resnet, val_loader)
    res_id_logits, res_id_y = predict_logits(resnet, test_id_loader)
    res_ood_logits, res_ood_y = predict_logits(resnet, ood_loader)
    res_test_metrics = evaluate_multilabel(res_id_logits, res_id_y)

    # Train Backbone 2: ConvNeXt-Atto (Lightweight Modern ConvNet Comparison)
    convnext, cnx_hist, cnx_time, cnx_params = train_model("convnext_atto", train_loader, val_loader, epochs=12, lr=1.5e-3)
    cnx_id_logits, cnx_id_y = predict_logits(convnext, test_id_loader)
    cnx_test_metrics = evaluate_multilabel(cnx_id_logits, cnx_id_y)

    # Track A: Quantization & Sensitivity-Aware Mixed-Precision
    cal_idx = val_idx[:256]
    track_a = run_track_a_quantization(
        resnet, X[cal_idx], X[val_idx], Y[val_idx], X[test_id_idx], Y[test_id_idx]
    )

    # Track B: Unseen Compound Defect OOD Detection + Calibration
    track_b = run_track_b_ood(
        res_val_logits, res_val_y, res_id_logits, res_id_y, res_ood_logits, res_ood_y
    )

    # Grad-CAM interactive samples
    samples = extract_gradcam_samples(resnet, X[test_id_idx], Y[test_id_idx], X[ood_idx], Y[ood_idx])

    summary = {
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
        "dataset": {
            "name": "MixedWM38 (Wafer_Map_Datasets.npz)",
            "total_samples": int(len(X)),
            "id_train": int(len(train_idx)),
            "id_val": int(len(val_idx)),
            "id_test": int(len(test_id_idx)),
            "ood_unseen_3_4_mix": int(len(ood_idx)),
        },
        "backbones": {
            "resnet18": {
                "params": res_params,
                "train_sec": res_time,
                "test_metrics": res_test_metrics,
                "history": res_hist,
            },
            "convnext_atto": {
                "params": cnx_params,
                "train_sec": cnx_time,
                "test_metrics": cnx_test_metrics,
                "history": cnx_hist,
            },
        },
        "track_a_quantization": track_a,
        "track_b_ood": track_b,
        "samples": samples,
        "total_runtime_sec": round(time.perf_counter() - t_total, 1),
    }

    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full benchmark results to {out_json} in {summary['total_runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
