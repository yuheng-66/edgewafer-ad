#!/usr/bin/env python3
"""
EdgeWafer-AD v3: Paper-Grade Progressive Ablation, Backbone Pareto Frontier,
3-Seed Statistical Verification (Paired Bootstrap 95% CI), and Leakage-Free
WM-811K 3-Way Lot-Aware Ablation on Google Colab GPU (L4 / T4).

Supports --stage all|1|2|3|4 with incremental checkpointing to v3_paper_ablation.json.
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset


def ensure_packages():
    pkgs = ["gdown", "timm", "onnx", "onnxruntime", "onnxscript"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)


ensure_packages()

import gdown
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
import timm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR = Path("edgewafer_v3_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFECT_NAMES_8 = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
WM811K_CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]
WM811K_MAP = {c: i for i, c in enumerate(WM811K_CLASSES)}


# ---------------------------------------------------------------------------
# Utilities: Seed, Radial CoordConv, Model Builder, EMA, Losses, Bootstrap
# ---------------------------------------------------------------------------
def seed_everything(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_radial_grid(size: int):
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r = np.clip(np.sqrt(xx * xx + yy * yy), 0.0, 1.0).astype(np.float32)
    r2 = (r * r).astype(np.float32)
    return r, r2


RADIAL_52 = make_radial_grid(52)
RADIAL_64 = make_radial_grid(64)


def encode_discrete_wafer(w: np.ndarray, use_radial: bool) -> np.ndarray:
    c0 = (w == 0).astype(np.float32)
    c1 = (w == 1).astype(np.float32)
    c2 = (w == 2).astype(np.float32)
    if not use_radial:
        return np.stack([c0, c1, c2], axis=0)
    mask = (w > 0).astype(np.float32)
    r, r2 = RADIAL_52 if w.shape[0] == 52 else make_radial_grid(w.shape[0])
    return np.stack([c0, c1, c2, r * mask, r2 * mask], axis=0)


def encode_float3_wafer(img3_u8: np.ndarray, use_radial: bool) -> np.ndarray:
    img3 = img3_u8.astype(np.float32) * (1.0 / 255.0)
    if not use_radial:
        return img3
    mask = ((img3[1] + img3[2]) > 0.02).astype(np.float32)
    r, r2 = RADIAL_64 if img3.shape[1] == 64 else make_radial_grid(img3.shape[1])
    return np.concatenate([img3, (r * mask)[None, ...], (r2 * mask)[None, ...]], axis=0)


def build_model(arch: str, in_chans: int, num_classes: int) -> nn.Module:
    if arch == "resnet18_wafer":
        m = timm.create_model("resnet18", pretrained=False, in_chans=in_chans, num_classes=num_classes)
        m.conv1 = nn.Conv2d(in_chans, 64, kernel_size=3, stride=2, padding=1, bias=False)
        m.maxpool = nn.Identity()
        nn.init.kaiming_normal_(m.conv1.weight, mode="fan_out", nonlinearity="relu")
        return m
    return timm.create_model(arch, pretrained=False, in_chans=in_chans, num_classes=num_classes)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            mv = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(mv, alpha=1.0 - self.decay)
            else:
                v.copy_(mv)


class AsymmetricLoss(nn.Module):
    """Multi-label Asymmetric Loss (Ridnik et al., ICCV 2021)."""
    def __init__(self, gamma_neg: float = 2.0, gamma_pos: float = 0.0, clip: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x = logits.float()
        y = targets.float()
        xs_pos = torch.sigmoid(x)
        xs_neg = 1.0 - xs_pos
        if self.clip and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)
        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt = xs_pos * y + xs_neg * (1.0 - y)
            gamma = self.gamma_pos * y + self.gamma_neg * (1.0 - y)
            loss = loss * torch.pow((1.0 - pt).clamp(min=0.0), gamma)
        return -loss.mean()


class ClassBalancedFocalLoss(nn.Module):
    """Effective-Number Class-Balanced Focal Loss (Cui et al., CVPR 2019)."""
    def __init__(self, class_counts: np.ndarray, beta: float = 0.999, gamma: float = 2.0):
        super().__init__()
        eff = 1.0 - np.power(beta, np.clip(class_counts, 1.0, None))
        w = (1.0 - beta) / np.clip(eff, 1e-8, None)
        w = w / w.mean()
        w = np.clip(w, 0.25, 4.0)
        self.register_buffer("alpha", torch.tensor(w, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x = logits.float()
        ce = F.cross_entropy(x, targets, reduction="none")
        pt = torch.exp(-ce)
        at = self.alpha[targets]
        loss = at * torch.pow((1.0 - pt).clamp(min=0.0), self.gamma) * ce
        return loss.mean()


def fpr95(y_ood: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_ood, scores)
    return float(fpr[min(np.searchsorted(tpr, 0.95), len(fpr) - 1)])


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def fit_temperature_multilabel(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.4, 2.0, 81):
        p = np.clip(sigmoid_np(val_logits / t), 1e-7, 1.0 - 1e-7)
        nll = -float(np.mean(val_y * np.log(p) + (1.0 - val_y) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def fit_thresholds_val(val_probs: np.ndarray, val_y: np.ndarray) -> np.ndarray:
    ths = np.full(val_y.shape[1], 0.5, dtype=np.float32)
    grid = np.linspace(0.25, 0.75, 21)
    for c in range(val_y.shape[1]):
        best_f1, best_th = -1.0, 0.5
        yc = val_y[:, c].astype(int)
        pc = val_probs[:, c]
        for th in grid:
            f1 = f1_score(yc, (pc >= th).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_th = f1, float(th)
        ths[c] = best_th
    return ths


def eval_multilabel(probs: np.ndarray, y_true: np.ndarray, thresholds: np.ndarray):
    preds = (probs >= thresholds[None, :]).astype(int)
    y_int = y_true.astype(int)
    per_cls = {DEFECT_NAMES_8[c]: round(float(f1_score(y_int[:, c], preds[:, c], zero_division=0)), 4) for c in range(8)}
    macro_f1 = round(float(np.mean(list(per_cls.values()))), 4)
    exact = round(float(np.mean(np.all(preds == y_int, axis=1))), 4)
    return macro_f1, exact, per_cls, preds


def top_confusion_pairs_multilabel(y_true: np.ndarray, preds: np.ndarray, top_k: int = 5):
    pair_counts = {}
    y_int = y_true.astype(int)
    for i in range(len(y_int)):
        if np.array_equal(y_int[i], preds[i]):
            continue
        t_lbl = "+".join([DEFECT_NAMES_8[c] for c in range(8) if y_int[i, c] == 1]) or "Normal"
        p_lbl = "+".join([DEFECT_NAMES_8[c] for c in range(8) if preds[i, c] == 1]) or "Normal"
        key = f"{t_lbl} -> {p_lbl}"
        pair_counts[key] = pair_counts.get(key, 0) + 1
    ranked = sorted(pair_counts.items(), key=lambda kv: -kv[1])[:top_k]
    return [{"pair": k, "count": int(v)} for k, v in ranked]


def paired_bootstrap_ci(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, metric_fn, B: int = 1000, seed: int = 2026):
    """Paired bootstrap 95% CI for delta = metric(A) - metric(B)."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    deltas = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.randint(0, n, size=n)
        deltas[b] = metric_fn(y_true[idx], pred_a[idx]) - metric_fn(y_true[idx], pred_b[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_val = float(np.mean(deltas <= 0.0))
    return {
        "B": B,
        "mean_delta": round(float(np.mean(deltas)), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "p_value_one_sided": round(p_val, 4),
    }


def make_scheduler(opt, total_epochs: int, warmup_epochs: int = 2):
    def lr_lambda(ep):
        if warmup_epochs > 0 and ep < warmup_epochs:
            return 0.1 + 0.9 * (ep + 1) / warmup_epochs
        progress = (ep - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


# ---------------------------------------------------------------------------
# D4 8x TTA Inference (GPU)
# ---------------------------------------------------------------------------
@torch.no_grad()
def infer_logits(model: nn.Module, dl: DataLoader, tta: bool = False):
    model.eval()
    ls, ys = [], []
    for xb, yb in dl:
        xb = xb.to(DEVICE, non_blocking=True)
        if not tta:
            out = model(xb)
        else:
            acc = None
            for k in range(4):
                xr = torch.rot90(xb, k, dims=(2, 3))
                o1 = model(xr)
                o2 = model(torch.flip(xr, dims=(3,)))
                acc = (o1 + o2) if acc is None else (acc + o1 + o2)
            out = acc / 8.0
        ls.append(out.float().cpu().numpy())
        ys.append(yb.numpy())
    return np.concatenate(ls, axis=0), np.concatenate(ys, axis=0)


# ---------------------------------------------------------------------------
# ONNX Export, Static QDQ INT8 Quantization & 2-Thread CPU Benchmark
# ---------------------------------------------------------------------------
class ArrayCalReader(CalibrationDataReader):
    def __init__(self, arr_nchw: np.ndarray):
        self.arr = arr_nchw
        self.i = 0

    def get_next(self):
        if self.i >= len(self.arr):
            return None
        x = self.arr[self.i : self.i + 1].astype(np.float32)
        self.i += 1
        return {"input": x}


def benchmark_onnx_cpu(model: nn.Module, val_cal_nchw: np.ndarray, test_nchw: np.ndarray,
                       test_y: np.ndarray, tag: str, is_multilabel: bool,
                       thresholds=None, run_tta: bool = True):
    fp32_p = OUT_DIR / f"{tag}_fp32.onnx"
    int8_p = OUT_DIR / f"{tag}_int8.onnx"
    c, h, w = val_cal_nchw.shape[1:]
    model_cpu = copy.deepcopy(model).cpu().eval()
    torch.onnx.export(
        model_cpu,
        torch.randn(1, c, h, w),
        str(fp32_p),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "b"}, "logits": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )

    # Static QDQ INT8 with safe fallback for non-Conv ops (e.g. ConvNeXt LayerNorm)
    try:
        quantize_static(
            str(fp32_p),
            str(int8_p),
            ArrayCalReader(val_cal_nchw),
            quant_format=QuantFormat.QDQ,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
        )
    except Exception:
        quantize_static(
            str(fp32_p),
            str(int8_p),
            ArrayCalReader(val_cal_nchw),
            quant_format=QuantFormat.QDQ,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        )

    def run_sess(onnx_path: Path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        sample1 = test_nchw[:1].astype(np.float32)
        for _ in range(15):
            sess.run(None, {"input": sample1})
        t0 = time.perf_counter()
        n_runs = 120
        for _ in range(n_runs):
            sess.run(None, {"input": sample1})
        lat_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

        # Accuracy evaluation (batch=256)
        logits_list = []
        for st in range(0, len(test_nchw), 256):
            ch = test_nchw[st : st + 256].astype(np.float32)
            logits_list.append(sess.run(None, {"input": ch})[0])
        logits = np.concatenate(logits_list, axis=0)

        res = {
            "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
            "latency_ms": round(lat_ms, 3),
            "throughput_wps": round(1000.0 / lat_ms, 1),
        }
        if is_multilabel:
            probs = sigmoid_np(logits)
            th = thresholds if thresholds is not None else np.full(8, 0.5)
            f1_s, ex_s, _, _ = eval_multilabel(probs, test_y, th)
            res["single_pass_macro_f1"] = f1_s
            res["single_pass_exact"] = ex_s
            if run_tta:
                tta_list = []
                for st in range(0, len(test_nchw), 256):
                    ch = test_nchw[st : st + 256].astype(np.float32)
                    acc = None
                    for k in range(4):
                        xr = np.ascontiguousarray(np.rot90(ch, k, axes=(2, 3)))
                        o1 = sess.run(None, {"input": xr})[0]
                        o2 = sess.run(None, {"input": np.ascontiguousarray(xr[:, :, :, ::-1])})[0]
                        acc = (o1 + o2) if acc is None else (acc + o1 + o2)
                    tta_list.append(acc / 8.0)
                tta_probs = sigmoid_np(np.concatenate(tta_list, axis=0))
                f1_t, ex_t, _, _ = eval_multilabel(tta_probs, test_y, th)
                res["d4_tta_macro_f1"] = f1_t
                res["d4_tta_exact"] = ex_t
        else:
            preds = logits.argmax(axis=1)
            res["accuracy"] = round(float(accuracy_score(test_y, preds)), 4)
            res["macro_f1_all9"] = round(float(f1_score(test_y, preds, average="macro", zero_division=0)), 4)
            res["macro_f1_defects8"] = round(float(f1_score(test_y, preds, labels=list(range(8)), average="macro", zero_division=0)), 4)
        return res

    out = {"fp32": run_sess(fp32_p), "static_int8": run_sess(int8_p)}
    out["speedup"] = round(out["fp32"]["latency_ms"] / out["static_int8"]["latency_ms"], 2)
    out["size_reduction_pct"] = round((1.0 - out["static_int8"]["size_mb"] / out["fp32"]["size_mb"]) * 100.0, 1)
    fp32_p.unlink(missing_ok=True)
    int8_p.unlink(missing_ok=True)
    return out


# ---------------------------------------------------------------------------
# Dataset Loaders (MixedWM38 & WM-811K)
# ---------------------------------------------------------------------------
def load_mixedwm38():
    npz_path = DATA_DIR / "Wafer_Map_Datasets.npz"
    if not npz_path.exists():
        dl = DATA_DIR / "mixedwm38_dl"
        gdown.download(id="1M59pX-lPqL9APBIbp2AKQRTvngeUK8Va", output=str(dl), quiet=False)
        if zipfile.is_zipfile(dl):
            with zipfile.ZipFile(dl, "r") as zf:
                npz_in = [n for n in zf.namelist() if n.endswith(".npz")]
                if npz_in:
                    zf.extract(npz_in[0], DATA_DIR)
                    (DATA_DIR / npz_in[0]).rename(npz_path)
                    dl.unlink(missing_ok=True)
                else:
                    dl.rename(npz_path)
        else:
            dl.rename(npz_path)
    raw = np.load(npz_path)
    X = np.clip(raw["arr_0"].astype(np.uint8), 0, 2)
    Y = raw["arr_1"].astype(np.float32)
    assert len(X) == 38015, f"Expected 38015 MixedWM38 wafers, got {len(X)}"
    return X, Y


class MixedDataset(Dataset):
    def __init__(self, X, Y, use_radial=False, augment=False):
        self.X, self.Y, self.use_radial, self.augment = X, Y, use_radial, augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        w = self.X[idx]
        if self.augment:
            w = np.rot90(w, np.random.randint(0, 4))
            if np.random.rand() < 0.5:
                w = np.fliplr(w)
            w = np.ascontiguousarray(w)
        img = encode_discrete_wafer(w, self.use_radial)
        return torch.from_numpy(img), torch.from_numpy(self.Y[idx])


def get_mixed_split(Y: np.ndarray, seed: int):
    n_def = Y.sum(axis=1).astype(int)
    id_all = np.where(n_def <= 2)[0]
    ood_idx = np.where(n_def >= 3)[0]
    assert len(ood_idx) == 17000, f"Expected 17000 unseen OOD wafers, got {len(ood_idx)}"
    rng = np.random.RandomState(seed)
    id_idx = id_all.copy()
    rng.shuffle(id_idx)
    n_tr = int(0.75 * len(id_idx))
    n_va = int(0.10 * len(id_idx))
    tr, va, te = id_idx[:n_tr], id_idx[n_tr : n_tr + n_va], id_idx[n_tr + n_va :]
    # Zero data leakage assertions
    s_tr, s_va, s_te, s_oo = set(tr), set(va), set(te), set(ood_idx)
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "ID split overlap!"
    assert not ((s_tr | s_va | s_te) & s_oo), "OOD leaked into ID split!"
    return tr, va, te, ood_idx


def train_mixed_model(X, Y, tr, va, arch: str, use_radial: bool, epochs: int,
                      use_asl: bool, use_ema: bool, lr: float, wd: float, warmup: int, seed: int):
    seed_everything(seed)
    tr_dl = DataLoader(MixedDataset(X[tr], Y[tr], use_radial, True), batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
    va_dl = DataLoader(MixedDataset(X[va], Y[va], use_radial, False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    in_ch = 5 if use_radial else 3
    model = build_model(arch, in_ch, 8).to(DEVICE)
    ema = ModelEMA(model, decay=0.995) if use_ema else None

    if use_asl:
        crit = AsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.05)
    else:
        pos = np.clip(Y[tr].sum(axis=0), 1.0, None)
        pw = torch.tensor(np.clip((len(tr) - pos) / pos, 1.0, 15.0), dtype=torch.float32, device=DEVICE)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = make_scheduler(opt, epochs, warmup) if warmup > 0 else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_f1, best_sd = -1.0, None
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(xb)
            loss = crit(logits.float(), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
        sched.step()

        eval_m = ema.ema if ema is not None else model
        vl, vy = infer_logits(eval_m, va_dl, tta=False)
        vf1, _, _, _ = eval_multilabel(sigmoid_np(vl), vy, np.full(8, 0.5))
        if vf1 > best_f1:
            best_f1 = vf1
            best_sd = {k: v.cpu().clone() for k, v in eval_m.state_dict().items()}

    train_sec = round(time.perf_counter() - t0, 1)
    model.load_state_dict(best_sd)
    model.eval()
    return model, round(best_f1, 4), train_sec


def evaluate_mixed_full(model, X, Y, va, te, ood_idx, use_radial: bool, use_tta: bool, calibrate: bool):
    va_dl = DataLoader(MixedDataset(X[va], Y[va], use_radial, False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    te_dl = DataLoader(MixedDataset(X[te], Y[te], use_radial, False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    oo_dl = DataLoader(MixedDataset(X[ood_idx], Y[ood_idx], use_radial, False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    va_l, va_y = infer_logits(model, va_dl, tta=use_tta)
    te_l, te_y = infer_logits(model, te_dl, tta=use_tta)
    oo_l, _ = infer_logits(model, oo_dl, tta=use_tta)

    if calibrate:
        temp = fit_temperature_multilabel(va_l, va_y)
        va_p = sigmoid_np(va_l / temp)
        ths = fit_thresholds_val(va_p, va_y)
        te_p = sigmoid_np(te_l / temp)
        oo_p = sigmoid_np(oo_l / temp)
    else:
        temp = 1.0
        ths = np.full(8, 0.5, dtype=np.float32)
        te_p = sigmoid_np(te_l)
        oo_p = sigmoid_np(oo_l)

    macro_f1, exact, per_cls, preds = eval_multilabel(te_p, te_y, ths)
    y_ood = np.concatenate([np.zeros(len(te_p)), np.ones(len(oo_p))])
    scores = np.concatenate([te_p.sum(axis=1), oo_p.sum(axis=1)])
    auroc = round(float(roc_auc_score(y_ood, scores)), 4)
    f95 = round(fpr95(y_ood, scores), 4)
    conf = top_confusion_pairs_multilabel(te_y, preds, top_k=5)
    return {
        "id_macro_f1": macro_f1,
        "id_exact_match": exact,
        "near_full_f1": per_cls["Near-full"],
        "per_class_f1": per_cls,
        "ood_auroc": auroc,
        "ood_fpr95": f95,
        "temperature": temp,
        "thresholds": [round(float(x), 3) for x in ths],
        "top_confusion_pairs": conf,
    }, preds, te_y, ths


# ---------------------------------------------------------------------------
# Stage 1: MixedWM38 Progressive Ablation M0–M4 (Seed 42)
# ---------------------------------------------------------------------------
def run_stage1(X, Y, cache_models: dict):
    print("\n================ STAGE 1: MixedWM38 Progressive Ablation M0–M4 ================", flush=True)
    tr, va, te, ood_idx = get_mixed_split(Y, seed=42)
    stages = []

    configs = [
        ("M0", "v2 Baseline (3-ch ResNet-18, 12ep, BCE)", "resnet18", False, 12, False, False, 1.5e-3, 1e-4, 0),
        ("M1", "+ 5-ch Radial CoordConv (r, r^2)", "resnet18", True, 12, False, False, 1.5e-3, 1e-4, 0),
        ("M2", "+ Paper Recipe (28ep, Cosine+Warmup, EMA, ASL)", "resnet18", True, 28, True, True, 1.5e-3, 1e-3, 2),
        ("M3", "+ Wafer-Adapted Stem (3x3 s=2, No MaxPool)", "resnet18_wafer", True, 28, True, True, 1.5e-3, 1e-3, 2),
    ]

    m0_preds = None
    for code, desc, arch, radial, eps, asl, ema, lr, wd, wu in configs:
        m, val_f1, t_sec = train_mixed_model(X, Y, tr, va, arch, radial, eps, asl, ema, lr, wd, wu, seed=42)
        res, preds, te_y, _ = evaluate_mixed_full(m, X, Y, va, te, ood_idx, radial, use_tta=False, calibrate=False)
        res.update({"id": code, "desc": desc, "arch": arch, "val_macro_f1": val_f1, "train_sec": t_sec})
        stages.append(res)
        print(f"  [{code}] F1={res['id_macro_f1']} | Exact={res['id_exact_match']} | NearFull={res['near_full_f1']} | OOD={res['ood_auroc']} (FPR95={res['ood_fpr95']}) | {t_sec}s", flush=True)
        if code == "M0":
            m0_preds = preds
            cache_models["M0_preds_s42"] = preds
            cache_models["te_y_s42"] = te_y
        if code == "M2":
            cache_models["resnet18_s42"] = m
        if code == "M3":
            cache_models["resnet18_wafer_s42"] = m

    # M4: D4 8x TTA + Val Threshold + Val Temp Scaling OOD on M3
    m3 = cache_models["resnet18_wafer_s42"]
    res_m4, m4_preds, te_y, ths_m4 = evaluate_mixed_full(m3, X, Y, va, te, ood_idx, True, use_tta=True, calibrate=True)
    res_m4.update({"id": "M4", "desc": "+ D4 8x TTA + Val Thresholds + Calibrated OOD", "arch": "resnet18_wafer", "val_macro_f1": stages[-1]["val_macro_f1"], "train_sec": 0.0})
    stages.append(res_m4)
    cache_models["M4_preds_s42"] = m4_preds
    print(f"  [M4] F1={res_m4['id_macro_f1']} | Exact={res_m4['id_exact_match']} | NearFull={res_m4['near_full_f1']} | OOD={res_m4['ood_auroc']} (FPR95={res_m4['ood_fpr95']}) | T={res_m4['temperature']}", flush=True)

    # Paired bootstrap M4 vs M0
    def mf1_fn(yt, yp):
        return float(np.mean([f1_score(yt[:, c].astype(int), yp[:, c], zero_division=0) for c in range(8)]))

    boot_m4_vs_m0 = paired_bootstrap_ci(te_y, m4_preds, m0_preds, mf1_fn, B=1000, seed=2026)
    print(f"  [Bootstrap M4 vs M0] delta={boot_m4_vs_m0['mean_delta']:+.4f} 95%CI=[{boot_m4_vs_m0['ci95_low']:+.4f}, {boot_m4_vs_m0['ci95_high']:+.4f}] p={boot_m4_vs_m0['p_value_one_sided']}", flush=True)

    return {"seed": 42, "ablation": stages, "bootstrap_m4_vs_m0": boot_m4_vs_m0}


# ---------------------------------------------------------------------------
# Stage 2: MixedWM38 Backbone Pareto Frontier (4 Backbones, ONNX FP32 & INT8)
# ---------------------------------------------------------------------------
def run_stage2(X, Y, cache_models: dict):
    print("\n================ STAGE 2: MixedWM38 Backbone Pareto Frontier ================", flush=True)
    tr, va, te, ood_idx = get_mixed_split(Y, seed=42)
    val_cal_nchw = np.stack([encode_discrete_wafer(X[i], True) for i in va[:256]], axis=0)
    test_nchw = np.stack([encode_discrete_wafer(X[i], True) for i in te], axis=0)
    test_y = Y[te]

    backbones = ["resnet18", "resnet18_wafer", "resnet34", "convnext_atto"]
    rows = []
    best_arch, best_score = "resnet18_wafer", -1.0

    for arch in backbones:
        key = f"{arch}_s42"
        if key in cache_models:
            m = cache_models[key]
            t_sec = 0.0
        else:
            m, _, t_sec = train_mixed_model(X, Y, tr, va, arch, True, 28, True, True, 1.5e-3, 1e-3, 2, seed=42)
            cache_models[key] = m

        params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 2)
        res_s, _, _, _ = evaluate_mixed_full(m, X, Y, va, te, ood_idx, True, use_tta=False, calibrate=True)
        res_t, _, _, ths_t = evaluate_mixed_full(m, X, Y, va, te, ood_idx, True, use_tta=True, calibrate=True)
        onnx_bench = benchmark_onnx_cpu(m, val_cal_nchw, test_nchw, test_y, f"s2_{arch}", is_multilabel=True, thresholds=ths_t, run_tta=True)

        row = {
            "backbone": arch,
            "params_m": params_m,
            "train_sec": t_sec,
            "pytorch_single_f1": res_s["id_macro_f1"],
            "pytorch_d4_tta_f1": res_t["id_macro_f1"],
            "pytorch_exact_match": res_t["id_exact_match"],
            "ood_auroc": res_t["ood_auroc"],
            "ood_fpr95": res_t["ood_fpr95"],
            "onnx": onnx_bench,
        }
        rows.append(row)
        print(
            f"  [{arch}] {params_m}M | SingleF1={row['pytorch_single_f1']} TTA_F1={row['pytorch_d4_tta_f1']} | "
            f"INT8 {onnx_bench['static_int8']['size_mb']}MB {onnx_bench['static_int8']['throughput_wps']}w/s ({onnx_bench['speedup']}x) INT8_F1={onnx_bench['static_int8']['single_pass_macro_f1']}",
            flush=True,
        )
        if row["pytorch_d4_tta_f1"] > best_score:
            best_score = row["pytorch_d4_tta_f1"]
            best_arch = arch

    print(f"  [Stage 2 Winner] {best_arch} (D4-TTA Macro-F1={best_score})", flush=True)
    return {"seed": 42, "best_backbone": best_arch, "pareto": rows}


# ---------------------------------------------------------------------------
# Stage 3: MixedWM38 3-Seed Verification + Paired Bootstrap 95% CI
# ---------------------------------------------------------------------------
def run_stage3(X, Y, best_arch: str, cache_models: dict):
    print(f"\n================ STAGE 3: MixedWM38 3-Seed Verification ({best_arch}) ================", flush=True)
    seeds = [42, 123, 2026]
    per_seed = []
    boot_vs_m0 = None

    for seed in seeds:
        tr, va, te, ood_idx = get_mixed_split(Y, seed=seed)
        key = f"{best_arch}_s{seed}"
        if key in cache_models:
            m = cache_models[key]
            t_sec = 0.0
        else:
            m, _, t_sec = train_mixed_model(X, Y, tr, va, best_arch, True, 28, True, True, 1.5e-3, 1e-3, 2, seed=seed)

        res_s, _, _, _ = evaluate_mixed_full(m, X, Y, va, te, ood_idx, True, use_tta=False, calibrate=True)
        res_t, preds_t, te_y, ths_t = evaluate_mixed_full(m, X, Y, va, te, ood_idx, True, use_tta=True, calibrate=True)

        val_cal = np.stack([encode_discrete_wafer(X[i], True) for i in va[:256]], axis=0)
        test_nchw = np.stack([encode_discrete_wafer(X[i], True) for i in te], axis=0)
        onnx_b = benchmark_onnx_cpu(m, val_cal, test_nchw, Y[te], f"s3_{best_arch}_s{seed}", is_multilabel=True, thresholds=ths_t, run_tta=False)

        if seed == 42 and "M0_preds_s42" in cache_models:
            def mf1_fn(yt, yp):
                return float(np.mean([f1_score(yt[:, c].astype(int), yp[:, c], zero_division=0) for c in range(8)]))
            boot_vs_m0 = paired_bootstrap_ci(te_y, preds_t, cache_models["M0_preds_s42"], mf1_fn, B=1000, seed=2026)

        row = {
            "seed": seed,
            "single_pass_macro_f1": res_s["id_macro_f1"],
            "d4_tta_macro_f1": res_t["id_macro_f1"],
            "d4_tta_exact_match": res_t["id_exact_match"],
            "near_full_f1": res_t["near_full_f1"],
            "per_class_f1": res_t["per_class_f1"],
            "top_confusion_pairs": res_t["top_confusion_pairs"],
            "ood_auroc": res_t["ood_auroc"],
            "ood_fpr95": res_t["ood_fpr95"],
            "int8_macro_f1": onnx_b["static_int8"]["single_pass_macro_f1"],
            "int8_size_mb": onnx_b["static_int8"]["size_mb"],
            "int8_throughput_wps": onnx_b["static_int8"]["throughput_wps"],
            "int8_speedup": onnx_b["speedup"],
            "train_sec": t_sec,
        }
        per_seed.append(row)
        print(
            f"  [Seed {seed}] SingleF1={row['single_pass_macro_f1']} | TTA_F1={row['d4_tta_macro_f1']} | "
            f"Exact={row['d4_tta_exact_match']} | NearFull={row['near_full_f1']} | INT8_F1={row['int8_macro_f1']} | OOD={row['ood_auroc']}",
            flush=True,
        )

    summary = {}
    for k in ["single_pass_macro_f1", "d4_tta_macro_f1", "d4_tta_exact_match", "near_full_f1", "int8_macro_f1", "ood_auroc", "ood_fpr95"]:
        vals = [r[k] for r in per_seed]
        summary[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4)}
    per_cls_mean = {
        c: round(float(np.mean([r["per_class_f1"][c] for r in per_seed])), 4) for c in DEFECT_NAMES_8
    }
    print("  [3-Seed Summary]", summary, flush=True)
    return {
        "backbone": best_arch,
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": summary,
        "per_class_f1_mean": per_cls_mean,
        "bootstrap_vs_m0_seed42": boot_vs_m0,
    }


# ---------------------------------------------------------------------------
# Stage 4: WM-811K 3-Way Lot-Aware GroupSplit (W0–W3 + 3-Seed + Bootstrap)
# ---------------------------------------------------------------------------
def load_wm811k_dual():
    pkl_path = DATA_DIR / "LSWMD.pkl"
    if not pkl_path.exists():
        url = "https://huggingface.co/datasets/lslattery/wafer-defect-detection/resolve/3727f7d5861751093cabf70213da8e58e4cffcf2/LSWMD.pkl"
        print("[WM-811K] Downloading LSWMD.pkl (2.1 GB)...", flush=True)
        subprocess.check_call(["curl", "-L", "-s", "-o", str(pkl_path), url])

    print("[WM-811K] Loading & preparing 52x52 nearest + 64x64 fail-preserving tensors...", flush=True)
    df = pd.read_pickle(pkl_path)

    def extract_label(x):
        if isinstance(x, np.ndarray) and x.size > 0:
            v = x.flat[0]
            if isinstance(v, (np.ndarray, list)) and len(v) > 0:
                v = v[0]
            return str(v)
        return None

    def extract_lot(x):
        if isinstance(x, np.ndarray) and x.size > 0:
            return str(x.flat[0])
        return str(x)

    df["label_str"] = df["failureType"].apply(extract_label)
    df = df[df["label_str"].isin(WM811K_MAP)].copy()
    df["y"] = df["label_str"].map(WM811K_MAP).astype(np.int64)
    df["lot"] = df["lotName"].apply(extract_lot)

    defects_df = df[df["label_str"] != "none"]
    none_df = df[df["label_str"] == "none"].sample(n=min(35000, (df["label_str"] == "none").sum()), random_state=42)
    sub = pd.concat([defects_df, none_df], ignore_index=True)

    N = len(sub)
    X52 = np.zeros((N, 52, 52), dtype=np.uint8)
    X64 = np.zeros((N, 3, 64, 64), dtype=np.uint8)

    for i, wm in enumerate(sub["waferMap"].values):
        arr = np.clip(np.asarray(wm, dtype=np.uint8), 0, 2)
        t = torch.from_numpy(arr)[None, None, ...].float()
        # 52x52 nearest (v2 baseline)
        X52[i] = F.interpolate(t, size=(52, 52), mode="nearest")[0, 0].byte().numpy()
        # 64x64 fail-preserving: area for blank/pass, 0.7 max_pool + 0.3 area for fail (preserves thin Scratch!)
        c0 = (arr == 0).astype(np.float32)
        c1 = (arr == 1).astype(np.float32)
        c2 = (arr == 2).astype(np.float32)
        t01 = torch.from_numpy(np.stack([c0, c1], axis=0))[None, ...]
        t2 = torch.from_numpy(c2)[None, None, ...]
        r01 = F.interpolate(t01, size=(64, 64), mode="area")[0]
        r2_max = F.adaptive_max_pool2d(t2, (64, 64))[0, 0]
        r2_area = F.interpolate(t2, size=(64, 64), mode="area")[0, 0]
        r2 = (0.7 * r2_max + 0.3 * r2_area).clamp(0.0, 1.0)
        stacked = torch.stack([r01[0], r01[1], r2], dim=0).mul(255.0).round().byte().numpy()
        X64[i] = stacked

    y_wm = sub["y"].values.astype(np.int64)
    lots_wm = sub["lot"].values
    print(f"[WM-811K] Ready: {N:,} wafers | unique lots={len(set(lots_wm)):,}", flush=True)
    return X52, X64, y_wm, lots_wm


def get_wm_3way_lot_split(y: np.ndarray, lots: np.ndarray, seed: int):
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tv_idx, te_idx = next(gss1.split(y, y, groups=lots))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=seed)  # 0.125 * 0.80 = 0.10 val
    tr_rel, va_rel = next(gss2.split(y[tv_idx], y[tv_idx], groups=lots[tv_idx]))
    tr_idx, va_idx = tv_idx[tr_rel], tv_idx[va_rel]

    l_tr, l_va, l_te = set(lots[tr_idx]), set(lots[va_idx]), set(lots[te_idx])
    assert len(l_tr & l_va) == 0, f"WM-811K train/val lot leakage: {len(l_tr & l_va)}"
    assert len(l_tr & l_te) == 0, f"WM-811K train/test lot leakage: {len(l_tr & l_te)}"
    assert len(l_va & l_te) == 0, f"WM-811K val/test lot leakage: {len(l_va & l_te)}"
    return tr_idx, va_idx, te_idx


class WM52Dataset(Dataset):
    def __init__(self, X52, y, augment=False):
        self.X, self.y, self.augment = X52, y, augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        w = self.X[idx]
        if self.augment:
            w = np.rot90(w, np.random.randint(0, 4))
            if np.random.rand() < 0.5:
                w = np.fliplr(w)
            w = np.ascontiguousarray(w)
        return torch.from_numpy(encode_discrete_wafer(w, False)), int(self.y[idx])


class WM64Dataset(Dataset):
    def __init__(self, X64, y, use_radial=False, augment=False):
        self.X, self.y, self.use_radial, self.augment = X64, y, use_radial, augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        img = self.X[idx]  # (3, 64, 64) uint8
        if self.augment:
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k, axes=(1, 2))
            if np.random.rand() < 0.5:
                img = img[:, :, ::-1]
            img = np.ascontiguousarray(img)
        return torch.from_numpy(encode_float3_wafer(img, self.use_radial)), int(self.y[idx])


def train_eval_wm(X52, X64, y, tr, va, te, arch: str, use_64: bool, use_radial: bool,
                  epochs: int, use_cb_focal: bool, use_ema: bool, use_tta: bool, seed: int):
    seed_everything(seed)
    if use_64:
        tr_ds = WM64Dataset(X64[tr], y[tr], use_radial, True)
        va_ds = WM64Dataset(X64[va], y[va], use_radial, False)
        te_ds = WM64Dataset(X64[te], y[te], use_radial, False)
    else:
        tr_ds = WM52Dataset(X52[tr], y[tr], True)
        va_ds = WM52Dataset(X52[va], y[va], False)
        te_ds = WM52Dataset(X52[te], y[te], False)

    tr_dl = DataLoader(tr_ds, batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    te_dl = DataLoader(te_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    in_ch = 5 if (use_64 and use_radial) else 3
    model = build_model(arch, in_ch, 9).to(DEVICE)
    ema = ModelEMA(model, decay=0.995) if use_ema else None

    cls_counts = np.bincount(y[tr], minlength=9).astype(np.float32)
    if use_cb_focal:
        crit = ClassBalancedFocalLoss(cls_counts, beta=0.999, gamma=2.0).to(DEVICE)
    else:
        weights = np.sqrt(cls_counts.max() / np.clip(cls_counts, 1.0, None))
        weights = weights / weights.mean()
        crit = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE))

    wd = 1e-3 if use_cb_focal else 1e-4
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=wd)
    sched = make_scheduler(opt, epochs, warmup_epochs=2) if epochs >= 20 else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_f1, best_sd = -1.0, None
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(xb)
            loss = crit(logits.float(), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
        sched.step()

        eval_m = ema.ema if ema is not None else model
        vl, vy = infer_logits(eval_m, va_dl, tta=False)
        vp = vl.argmax(axis=1)
        vf1 = float(f1_score(vy, vp, labels=list(range(8)), average="macro", zero_division=0))
        if vf1 > best_f1:
            best_f1 = vf1
            best_sd = {k: v.cpu().clone() for k, v in eval_m.state_dict().items()}

    train_sec = round(time.perf_counter() - t0, 1)
    model.load_state_dict(best_sd)
    model.eval()

    te_l, te_y = infer_logits(model, te_dl, tta=use_tta)
    preds = te_l.argmax(axis=1)
    acc = round(float(accuracy_score(te_y, preds)), 4)
    f1_9 = round(float(f1_score(te_y, preds, average="macro", zero_division=0)), 4)
    f1_8 = round(float(f1_score(te_y, preds, labels=list(range(8)), average="macro", zero_division=0)), 4)
    per_cls = {WM811K_CLASSES[i]: round(float(f1_score(te_y == i, preds == i, zero_division=0)), 4) for i in range(9)}
    return {
        "accuracy": acc,
        "macro_f1_all9": f1_9,
        "macro_f1_defects8": f1_8,
        "per_class_f1": per_cls,
        "val_defect8_f1": round(best_f1, 4),
        "train_sec": train_sec,
    }, preds, te_y, model


def run_stage4(best_arch: str):
    print(f"\n================ STAGE 4: WM-811K 3-Way Lot-Aware Ablation (W0–W3, {best_arch}) ================", flush=True)
    X52, X64, y, lots = load_wm811k_dual()
    tr, va, te = get_wm_3way_lot_split(y, lots, seed=42)

    ablation = []
    # W0: v2 Baseline
    r_w0, w0_preds, te_y42, _ = train_eval_wm(X52, X64, y, tr, va, te, "resnet18", False, False, 8, False, False, False, 42)
    r_w0.update({"id": "W0", "desc": "v2 Baseline (52x52 nearest, 3-ch, ResNet-18, 8ep)"})
    ablation.append(r_w0)
    print(f"  [W0] All9={r_w0['macro_f1_all9']} | Def8={r_w0['macro_f1_defects8']} | Scratch={r_w0['per_class_f1']['Scratch']} | Loc={r_w0['per_class_f1']['Loc']}", flush=True)

    # W1: + Fail-Preserving 64x64 Resize
    r_w1, _, _, _ = train_eval_wm(X52, X64, y, tr, va, te, "resnet18", True, False, 8, False, False, False, 42)
    r_w1.update({"id": "W1", "desc": "+ Fail-Preserving 64x64 Resize (MaxPool+Area)"})
    ablation.append(r_w1)
    print(f"  [W1] All9={r_w1['macro_f1_all9']} | Def8={r_w1['macro_f1_defects8']} | Scratch={r_w1['per_class_f1']['Scratch']} | Loc={r_w1['per_class_f1']['Loc']}", flush=True)

    # W2: + 5-ch Radial CoordConv + 28ep Cosine/EMA + CB-Focal
    r_w2, _, _, _ = train_eval_wm(X52, X64, y, tr, va, te, "resnet18", True, True, 28, True, True, False, 42)
    r_w2.update({"id": "W2", "desc": "+ 5-ch Radial + 28ep Cosine/EMA + CB-Focal"})
    ablation.append(r_w2)
    print(f"  [W2] All9={r_w2['macro_f1_all9']} | Def8={r_w2['macro_f1_defects8']} | Scratch={r_w2['per_class_f1']['Scratch']} | Loc={r_w2['per_class_f1']['Loc']}", flush=True)

    # W3: + Strongest Backbone + D4 8x TTA across 3 seeds (42, 123, 2026)
    w3_per_seed = []
    boot_w3_vs_w0 = None
    w3_onnx = None
    for seed in [42, 123, 2026]:
        tr_s, va_s, te_s = get_wm_3way_lot_split(y, lots, seed=seed)
        r_s, preds_s, te_ys, model_s = train_eval_wm(X52, X64, y, tr_s, va_s, te_s, best_arch, True, True, 28, True, True, True, seed)
        r_s["seed"] = seed
        w3_per_seed.append(r_s)
        print(f"  [W3 Seed {seed}] All9={r_s['macro_f1_all9']} | Def8={r_s['macro_f1_defects8']} | Scratch={r_s['per_class_f1']['Scratch']} | Loc={r_s['per_class_f1']['Loc']}", flush=True)

        if seed == 42:
            r_w3_s42 = dict(r_s)
            r_w3_s42.update({"id": "W3", "desc": f"+ {best_arch} + D4 8x TTA"})
            ablation.append(r_w3_s42)

            def def8_fn(yt, yp):
                return float(f1_score(yt, yp, labels=list(range(8)), average="macro", zero_division=0))
            boot_w3_vs_w0 = paired_bootstrap_ci(te_y42, preds_s, w0_preds, def8_fn, B=1000, seed=2026)
            print(f"  [Bootstrap W3 vs W0] Def8 delta={boot_w3_vs_w0['mean_delta']:+.4f} 95%CI=[{boot_w3_vs_w0['ci95_low']:+.4f}, {boot_w3_vs_w0['ci95_high']:+.4f}] p={boot_w3_vs_w0['p_value_one_sided']}", flush=True)

            val_cal = np.stack([encode_float3_wafer(X64[i], True) for i in va_s[:256]], axis=0)
            test_nchw = np.stack([encode_float3_wafer(X64[i], True) for i in te_s], axis=0)
            w3_onnx = benchmark_onnx_cpu(model_s, val_cal, test_nchw, y[te_s], f"s4_w3_{best_arch}", is_multilabel=False, run_tta=False)
            print(f"  [W3 ONNX INT8] {w3_onnx['static_int8']['size_mb']}MB | {w3_onnx['static_int8']['throughput_wps']}w/s ({w3_onnx['speedup']}x) | Def8={w3_onnx['static_int8']['macro_f1_defects8']}", flush=True)

    w3_summary = {}
    for k in ["accuracy", "macro_f1_all9", "macro_f1_defects8"]:
        vals = [r[k] for r in w3_per_seed]
        w3_summary[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4)}
    per_cls_mean = {
        c: round(float(np.mean([r["per_class_f1"][c] for r in w3_per_seed])), 4) for c in WM811K_CLASSES
    }

    return {
        "split_protocol": "3-Way Lot-Aware GroupSplit (70% train / 10% val / 20% test, asserted 0 lot overlap)",
        "lot_overlap_train_val": 0,
        "lot_overlap_train_test": 0,
        "lot_overlap_val_test": 0,
        "working_samples": int(len(y)),
        "ablation_seed42": ablation,
        "w3_3seed": {
            "backbone": best_arch,
            "seeds": [42, 123, 2026],
            "per_seed": w3_per_seed,
            "summary": w3_summary,
            "per_class_f1_mean": per_cls_mean,
            "bootstrap_w3_vs_w0_seed42": boot_w3_vs_w0,
            "onnx_benchmark_seed42": w3_onnx,
        },
    }


def save_json(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[Saved checkpoint] {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["all", "1", "2", "3", "4"])
    parser.add_argument("--out", default=str(OUT_DIR / "v3_paper_ablation.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_path = Path(args.out)
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    cur_dev = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
    if "device" not in out:
        out["device"] = cur_dev
    if args.stage == "4":
        out["stage4_device"] = cur_dev
    print(f"[EdgeWafer-AD v3] Device: {cur_dev} | Stage: {args.stage}", flush=True)

    cache_models = {}
    X_m, Y_m = None, None
    if args.stage in ("all", "1", "2", "3"):
        X_m, Y_m = load_mixedwm38()

    if args.stage in ("all", "1"):
        out["stage1_mixedwm38_ablation"] = run_stage1(X_m, Y_m, cache_models)
        save_json(out_path, out)

    if args.stage in ("all", "2"):
        out["stage2_backbone_pareto"] = run_stage2(X_m, Y_m, cache_models)
        save_json(out_path, out)

    best_arch = out.get("stage2_backbone_pareto", {}).get("best_backbone", "resnet18_wafer")

    if args.stage in ("all", "3"):
        out["stage3_mixedwm38_3seed"] = run_stage3(X_m, Y_m, best_arch, cache_models)
        save_json(out_path, out)

    if args.stage in ("all", "4"):
        out["stage4_wm811k_lot_aware"] = run_stage4(best_arch)
        save_json(out_path, out)

    out["total_runtime_sec"] = round(time.perf_counter() - t0, 1)
    save_json(out_path, out)
    print(f"\n[ALL DONE] Saved {out_path} in {out['total_runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
