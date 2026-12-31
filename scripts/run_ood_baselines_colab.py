#!/usr/bin/env python3
"""
EdgeWafer-AD v3: 3-Seed OOD Detection Baselines Benchmark on MixedWM38 (Colab T4).

100% aligns with scripts/run_v3_paper_colab.py split, architecture (resnet18_wafer,
5-ch Radial CoordConv), and training recipe (28ep, AdamW, 2ep warmup + cosine,
ModelEMA 0.995, AsymmetricLoss, D4 augmentation, batch_size=256).

Evaluates 6 OOD methods (with both standard literature polarity and sign-aligned '+'
polarity for polarity-sensitive baselines) under dual inference protocols:
  - d4_tta (primary): D4 8x dihedral TTA
  - single_pass (appendix): single forward pass without TTA

Methods:
  1. MSP: msp_std (1 - max sigmoid), msp_pos (+max sigmoid)
  2. MaxLogit: maxlogit_std (-max z), maxlogit_pos (+max z)
  3. JointEnergy / LSE-Energy: joint_energy_std (-sum softplus), joint_energy_pos (+sum softplus),
     lse_energy_std (-logsumexp), lse_energy_pos (+logsumexp)
  4. ODIN: fixed T=1000, eps=0.0014, float32 grad on channels 0:3 only (clamped [0,1])
  5. Mahalanobis: 512-D penultimate features, ID-train-only bitmask class means (count >= 20),
     shared shrunk covariance (float64, lambda=1e-3)
  6. EDM (Ours): val-fitted temperature T*, sum_c sigmoid(z_c / T*)

Outputs:
  edgewafer_v3_out/v3_ood_baselines.json
"""

import copy
import json
import math
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset


def ensure_packages():
    pkgs = ["gdown", "timm"]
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
import timm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR = Path("edgewafer_v3_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]
DEFECT_NAMES_8 = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]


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


def encode_discrete_wafer(w: np.ndarray) -> np.ndarray:
    c0 = (w == 0).astype(np.float32)
    c1 = (w == 1).astype(np.float32)
    c2 = (w == 2).astype(np.float32)
    mask = (w > 0).astype(np.float32)
    r, r2 = RADIAL_52 if w.shape[0] == 52 else make_radial_grid(w.shape[0])
    return np.stack([c0, c1, c2, r * mask, r2 * mask], axis=0)


def build_resnet18_wafer(in_chans: int = 5, num_classes: int = 8) -> nn.Module:
    m = timm.create_model("resnet18", pretrained=False, in_chans=in_chans, num_classes=num_classes)
    m.conv1 = nn.Conv2d(in_chans, 64, kernel_size=3, stride=2, padding=1, bias=False)
    m.maxpool = nn.Identity()
    nn.init.kaiming_normal_(m.conv1.weight, mode="fan_out", nonlinearity="relu")
    return m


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


def make_scheduler(opt, total_epochs: int = 28, warmup_epochs: int = 2):
    def lr_lambda(ep):
        if warmup_epochs > 0 and ep < warmup_epochs:
            return 0.1 + 0.9 * (ep + 1) / warmup_epochs
        progress = (ep - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def softplus_np(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def logsumexp_np(x: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def fit_temperature_multilabel(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.4, 2.0, 81):
        p = np.clip(sigmoid_np(val_logits / t), 1e-7, 1.0 - 1e-7)
        nll = -float(np.mean(val_y * np.log(p) + (1.0 - val_y) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def calc_fpr95(y_ood: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_ood, scores)
    return float(fpr[min(np.searchsorted(tpr, 0.95), len(fpr) - 1)])


def eval_ood_metrics(y_ood: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "auroc": round(float(roc_auc_score(y_ood, scores)), 4),
        "aupr": round(float(average_precision_score(y_ood, scores)), 4),
        "fpr95": round(float(calc_fpr95(y_ood, scores)), 4),
    }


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
    def __init__(self, X, Y, augment: bool = False):
        self.X, self.Y, self.augment = X, Y, augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        w = self.X[idx]
        if self.augment:
            w = np.rot90(w, np.random.randint(0, 4))
            if np.random.rand() < 0.5:
                w = np.fliplr(w)
            w = np.ascontiguousarray(w)
        img = encode_discrete_wafer(w)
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
    # 4 zero-leakage assertions
    s_tr, s_va, s_te, s_oo = set(tr), set(va), set(te), set(ood_idx)
    assert len(tr) == 15761 and len(va) == 2101 and len(te) == 3153, "Unexpected split sizes!"
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "ID split overlap!"
    assert not ((s_tr | s_va | s_te) & s_oo), "OOD leaked into ID split!"
    assert len(s_tr | s_va | s_te | s_oo) == 38015, "Split partition mismatch!"
    return tr, va, te, ood_idx


@torch.no_grad()
def infer_logits_and_features(model: nn.Module, dl: DataLoader, tta: bool = False):
    model.eval()
    logits_all, feats_all, ys_all = [], [], []
    for xb, yb in dl:
        xb = xb.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            if not tta:
                f = model.forward_head(model.forward_features(xb), pre_logits=True)
                l = model.get_classifier()(f)
            else:
                acc_f, acc_l = None, None
                for k in range(4):
                    xr = torch.rot90(xb, k, dims=(2, 3))
                    f1 = model.forward_head(model.forward_features(xr), pre_logits=True)
                    l1 = model.get_classifier()(f1)
                    xr_f = torch.flip(xr, dims=(3,))
                    f2 = model.forward_head(model.forward_features(xr_f), pre_logits=True)
                    l2 = model.get_classifier()(f2)
                    acc_f = (f1 + f2) if acc_f is None else (acc_f + f1 + f2)
                    acc_l = (l1 + l2) if acc_l is None else (acc_l + l1 + l2)
                f = acc_f / 8.0
                l = acc_l / 8.0
        logits_all.append(l.float().cpu().numpy())
        feats_all.append(f.float().cpu().numpy())
        ys_all.append(yb.numpy())
    return (
        np.concatenate(logits_all, axis=0),
        np.concatenate(feats_all, axis=0),
        np.concatenate(ys_all, axis=0),
    )


def infer_odin_logits(model: nn.Module, dl: DataLoader, t_odin: float = 1000.0, eps: float = 0.0014):
    """
    ODIN (Liang et al., ICLR 2018) adapted for 5-ch Radial CoordConv wafer maps:
    - Fixed literature hyperparameters: T_odin=1000, eps=0.0014 (no OOD tuning).
    - Float32 with AMP disabled for gradient stability.
    - Perturbs ONLY discrete wafer channels x[:, :3] and clamps to [0, 1];
      preserves static radial coordinate channels x[:, 3:5].
    - Returns both single-pass and D4 8x TTA logits on perturbed input x'.
    """
    model.eval()
    sp_list, tta_list = [], []
    for xb, _ in dl:
        xb = xb.to(DEVICE, non_blocking=True).float().detach().requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=False):
            logits = model(xb)
            c_hat = logits.argmax(dim=1)
            z_hat = logits.gather(1, c_hat.unsqueeze(1)).squeeze(1)
            # Maximize log(sigmoid(z_hat / T)) <=> minimize -logsigmoid(z_hat / T)
            loss = -F.logsigmoid(z_hat / t_odin).sum()
            grad = torch.autograd.grad(loss, xb)[0]

        with torch.no_grad():
            x_pert = xb.detach().clone()
            # Gradient descent on negative log-prob = subtract sign(grad)
            x_pert[:, :3] = (x_pert[:, :3] - eps * grad[:, :3].sign()).clamp(0.0, 1.0)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                l_sp = model(x_pert)
                acc = None
                for k in range(4):
                    xr = torch.rot90(x_pert, k, dims=(2, 3))
                    o1 = model(xr)
                    o2 = model(torch.flip(xr, dims=(3,)))
                    acc = (o1 + o2) if acc is None else (acc + o1 + o2)
                l_tta = acc / 8.0
        sp_list.append(l_sp.float().cpu().numpy())
        tta_list.append(l_tta.float().cpu().numpy())
    return np.concatenate(sp_list, axis=0), np.concatenate(tta_list, axis=0)


def fit_mahalanobis_id_train(tr_feats: np.ndarray, tr_y: np.ndarray, min_count: int = 20, lam: float = 1e-3):
    """
    Fit class-conditional Mahalanobis parameters strictly on ID training split:
    - Group by unique multi-label bitmask (only groups with count >= min_count).
    - Compute float64 group means mu_k and shared shrunk covariance:
      Sigma_lam = (1 - lam) * Sigma + lam * (trace(Sigma)/d) * I_d.
    """
    f64 = tr_feats.astype(np.float64)
    y_int = tr_y.astype(int)
    bits = (y_int * (1 << np.arange(8))).sum(axis=1)
    unique_bits, counts = np.unique(bits, return_counts=True)

    means = []
    residuals = []
    kept_groups = 0
    for b, cnt in zip(unique_bits, counts):
        if cnt < min_count:
            continue
        idx = np.where(bits == b)[0]
        grp = f64[idx]
        mu = grp.mean(axis=0)
        means.append(mu)
        residuals.append(grp - mu[None, :])
        kept_groups += 1

    means_arr = np.stack(means, axis=0)  # (K, D)
    res_all = np.concatenate(residuals, axis=0)  # (N_kept, D)
    d = res_all.shape[1]
    cov = (res_all.T @ res_all) / float(len(res_all))
    tr_avg = np.trace(cov) / float(d)
    cov_reg = (1.0 - lam) * cov + lam * tr_avg * np.eye(d, dtype=np.float64)
    precision = np.linalg.inv(cov_reg)
    return means_arr, precision, kept_groups, int(len(res_all))


def score_mahalanobis(feats: np.ndarray, means: np.ndarray, precision: np.ndarray) -> np.ndarray:
    f64 = feats.astype(np.float64)
    # Fast exact BLAS quadratic form: (f - mu) P (f - mu)^T
    n = len(f64)
    k = len(means)
    min_d2 = np.full(n, np.inf, dtype=np.float64)
    for j in range(k):
        diff = f64 - means[j][None, :]
        d2 = np.sum((diff @ precision) * diff, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return min_d2.astype(np.float64)


def train_mixed_model(X, Y, tr, va, seed: int):
    seed_everything(seed)
    tr_dl = DataLoader(MixedDataset(X[tr], Y[tr], augment=True), batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
    va_dl = DataLoader(MixedDataset(X[va], Y[va], augment=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    model = build_resnet18_wafer(5, 8).to(DEVICE)
    ema = ModelEMA(model, decay=0.995)
    crit = AsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = make_scheduler(opt, total_epochs=28, warmup_epochs=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_f1, best_sd = -1.0, None
    t0 = time.perf_counter()
    for _ in range(28):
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
            ema.update(model)
        sched.step()

        vl, _, vy = infer_logits_and_features(ema.ema, va_dl, tta=False)
        vp = sigmoid_np(vl)
        preds = (vp >= 0.5).astype(int)
        vy_i = vy.astype(int)
        vf1 = float(np.mean([f1_score(vy_i[:, c], preds[:, c], zero_division=0) for c in range(8)]))
        if vf1 > best_f1:
            best_f1 = vf1
            best_sd = {k: v.cpu().clone() for k, v in ema.ema.state_dict().items()}

    train_sec = round(time.perf_counter() - t0, 1)
    model.load_state_dict(best_sd)
    model.eval()
    return model, round(best_f1, 4), train_sec


def compute_all_scores(val_logits, val_y, te_logits, oo_logits, odin_te, odin_oo,
                       tr_feats, tr_y, te_feats, oo_feats, t_odin: float = 1000.0):
    t_star = fit_temperature_multilabel(val_logits, val_y)
    logits = np.concatenate([te_logits, oo_logits], axis=0)
    probs = sigmoid_np(logits)
    probs_cal = sigmoid_np(logits / t_star)

    odin_logits = np.concatenate([odin_te, odin_oo], axis=0)
    odin_probs = sigmoid_np(odin_logits / t_odin)

    means, prec, kept_groups, kept_samples = fit_mahalanobis_id_train(tr_feats, tr_y, min_count=20, lam=1e-3)
    maha_te = score_mahalanobis(te_feats, means, prec)
    maha_oo = score_mahalanobis(oo_feats, means, prec)
    maha_all = np.concatenate([maha_te, maha_oo], axis=0)

    max_p = probs.max(axis=1)
    max_z = logits.max(axis=1)
    je = softplus_np(logits).sum(axis=1)
    lse = logsumexp_np(logits, axis=1)
    odin_max_p = odin_probs.max(axis=1)

    scores = {
        "msp_std": 1.0 - max_p,
        "msp_pos": max_p,
        "maxlogit_std": -max_z,
        "maxlogit_pos": max_z,
        "joint_energy_std": -je,
        "joint_energy_pos": je,
        "lse_energy_std": -lse,
        "lse_energy_pos": lse,
        "odin_std": 1.0 - odin_max_p,
        "odin_pos": odin_max_p,
        "mahalanobis": maha_all,
        "edm": probs_cal.sum(axis=1),
    }
    meta = {
        "edm_temperature": t_star,
        "mahalanobis_kept_groups": kept_groups,
        "mahalanobis_kept_train_samples": kept_samples,
    }
    return scores, meta


def stratified_paired_bootstrap_batch(y_ood: np.ndarray, scores_dict: dict, target_names: list,
                                      B: int = 1000, seed: int = 2026) -> dict:
    """
    Stratified paired bootstrap resampling ID and OOD indices separately to preserve
    exact class prevalence (3,153 ID / 17,000 OOD). Uses shared bootstrap resamples
    across all baselines for exact paired comparison and 2x faster computation.
    Delta = metric(EDM) - metric(Baseline).
    """
    rng = np.random.RandomState(seed)
    idx_id = np.where(y_ood == 0)[0]
    idx_oo = np.where(y_ood == 1)[0]
    n_id, n_oo = len(idx_id), len(idx_oo)
    y_boot = np.concatenate([np.zeros(n_id, dtype=int), np.ones(n_oo, dtype=int)])

    boot_indices = [
        np.concatenate([rng.choice(idx_id, size=n_id, replace=True),
                        rng.choice(idx_oo, size=n_oo, replace=True)])
        for _ in range(B)
    ]

    def eval_boot(sc: np.ndarray):
        aucs = np.empty(B, dtype=np.float64)
        auprs = np.empty(B, dtype=np.float64)
        fprs = np.empty(B, dtype=np.float64)
        for b, idx in enumerate(boot_indices):
            s = sc[idx]
            aucs[b] = roc_auc_score(y_boot, s)
            auprs[b] = average_precision_score(y_boot, s)
            fprs[b] = calc_fpr95(y_boot, s)
        return aucs, auprs, fprs

    edm_auc, edm_aupr, edm_fpr = eval_boot(scores_dict["edm"])

    def summarize(arr, lower_is_better: bool = False):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p = float(np.mean(arr >= 0.0)) if lower_is_better else float(np.mean(arr <= 0.0))
        return {
            "mean_delta": round(float(np.mean(arr)), 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "p_value_one_sided": round(p, 4),
        }

    out = {}
    for name in target_names:
        b_auc, b_aupr, b_fpr = eval_boot(scores_dict[name])
        out[name] = {
            "B": B,
            "seed": seed,
            "delta_auroc": summarize(edm_auc - b_auc, lower_is_better=False),
            "delta_aupr": summarize(edm_aupr - b_aupr, lower_is_better=False),
            "delta_fpr95": summarize(edm_fpr - b_fpr, lower_is_better=True),
        }
    return out


def downsample_curve(x: np.ndarray, y: np.ndarray, n_pts: int = 200):
    if len(x) <= n_pts:
        idx = np.arange(len(x))
    else:
        idx = np.unique(np.linspace(0, len(x) - 1, n_pts).round().astype(int))
    return [round(float(v), 5) for v in x[idx]], [round(float(v), 5) for v in y[idx]]


def export_seed42_curves(y_ood: np.ndarray, scores_dict: dict, n_pts: int = 200, n_bins: int = 60):
    out = {}
    id_mask = y_ood == 0
    oo_mask = y_ood == 1
    for name, sc in scores_dict.items():
        fpr, tpr, _ = roc_curve(y_ood, sc)
        prec, rec, _ = precision_recall_curve(y_ood, sc)
        roc_x, roc_y = downsample_curve(fpr, tpr, n_pts=n_pts)
        pr_x, pr_y = downsample_curve(rec[::-1], prec[::-1], n_pts=n_pts)

        # Robust 0.5% - 99.5% range for clean histograms (avoids Mahalanobis extreme outliers)
        lo, hi = np.percentile(sc, [0.5, 99.5])
        if hi <= lo:
            lo, hi = float(sc.min()), float(sc.max()) + 1e-6
        edges = np.linspace(lo, hi, n_bins + 1)
        h_id, _ = np.histogram(sc[id_mask], bins=edges, density=True)
        h_oo, _ = np.histogram(sc[oo_mask], bins=edges, density=True)

        out[name] = {
            "roc": {"fpr": roc_x, "tpr": roc_y},
            "pr": {"recall": pr_x, "precision": pr_y},
            "hist": {
                "bin_edges": [round(float(v), 5) for v in edges],
                "id_density": [round(float(v), 5) for v in h_id],
                "ood_density": [round(float(v), 5) for v in h_oo],
                "id_mean": round(float(sc[id_mask].mean()), 4),
                "ood_mean": round(float(sc[oo_mask].mean()), 4),
            },
        }
    return out


def main():
    t_start = time.perf_counter()
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[EdgeWafer-AD OOD Baselines] Device: {dev_name}", flush=True)

    X, Y = load_mixedwm38()

    results = {
        "device": dev_name,
        "dataset": {
            "name": "MixedWM38",
            "total_samples": 38015,
            "id_train": 15761,
            "id_val": 2101,
            "id_test": 3153,
            "ood_unseen_3_4_mix": 17000,
            "ood_prevalence": round(17000.0 / (3153.0 + 17000.0), 4),
            "zero_leakage_asserted": True,
        },
        "protocol": {
            "arch": "resnet18_wafer",
            "in_chans": 5,
            "epochs": 28,
            "optimizer": "AdamW(lr=1.5e-3, wd=1e-3)",
            "ema_decay": 0.995,
            "loss": "AsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.05)",
            "odin_params": {"T_odin": 1000.0, "eps": 0.0014, "perturbed_channels": "0:3_clamped_0_1"},
            "mahalanobis_params": {"feature_dim": 512, "min_group_count": 20, "shrinkage_lambda": 1e-3, "fit_split": "id_train_only"},
            "edm_params": {"temperature_fit_split": "id_val_only"},
            "seeds": SEEDS,
        },
        "d4_tta": {"per_seed": [], "summary": {}, "bootstrap_seed42_vs_edm": {}, "seed42_curves": {}},
        "single_pass": {"per_seed": [], "summary": {}, "bootstrap_seed42_vs_edm": {}},
    }

    method_names = [
        "msp_std", "msp_pos",
        "maxlogit_std", "maxlogit_pos",
        "joint_energy_std", "joint_energy_pos",
        "lse_energy_std", "lse_energy_pos",
        "odin_std", "odin_pos",
        "mahalanobis", "edm",
    ]
    bootstrap_targets = [
        "joint_energy_pos", "mahalanobis", "odin_std", "odin_pos",
        "msp_std", "msp_pos", "maxlogit_std", "maxlogit_pos",
        "joint_energy_std", "lse_energy_std", "lse_energy_pos",
    ]

    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---", flush=True)
        tr, va, te, ood_idx = get_mixed_split(Y, seed=seed)
        model, best_vf1, train_sec = train_mixed_model(X, Y, tr, va, seed=seed)
        print(f"  Trained resnet18_wafer in {train_sec}s (best val F1={best_vf1})", flush=True)

        tr_dl = DataLoader(MixedDataset(X[tr], Y[tr], False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
        va_dl = DataLoader(MixedDataset(X[va], Y[va], False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
        te_dl = DataLoader(MixedDataset(X[te], Y[te], False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
        oo_dl = DataLoader(MixedDataset(X[ood_idx], Y[ood_idx], False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

        y_ood = np.concatenate([np.zeros(len(te), dtype=int), np.ones(len(ood_idx), dtype=int)])

        # ODIN perturbed forward passes (both single_pass and d4_tta)
        t_o = time.perf_counter()
        odin_te_sp, odin_te_tta = infer_odin_logits(model, te_dl, t_odin=1000.0, eps=0.0014)
        odin_oo_sp, odin_oo_tta = infer_odin_logits(model, oo_dl, t_odin=1000.0, eps=0.0014)
        print(f"  ODIN inference done in {time.perf_counter() - t_o:.1f}s", flush=True)

        for mode, use_tta, od_te, od_oo in [
            ("d4_tta", True, odin_te_tta, odin_oo_tta),
            ("single_pass", False, odin_te_sp, odin_oo_sp),
        ]:
            t_m = time.perf_counter()
            _, tr_f, tr_y = infer_logits_and_features(model, tr_dl, tta=use_tta)
            va_l, _, va_y = infer_logits_and_features(model, va_dl, tta=use_tta)
            te_l, te_f, _ = infer_logits_and_features(model, te_dl, tta=use_tta)
            oo_l, oo_f, _ = infer_logits_and_features(model, oo_dl, tta=use_tta)

            scores, meta = compute_all_scores(va_l, va_y, te_l, oo_l, od_te, od_oo, tr_f, tr_y, te_f, oo_f)
            metrics = {m: eval_ood_metrics(y_ood, scores[m]) for m in method_names}
            results[mode]["per_seed"].append({
                "seed": seed,
                "train_sec": train_sec,
                "val_macro_f1": best_vf1,
                "meta": meta,
                "metrics": metrics,
            })
            print(
                f"  [{mode}] ({time.perf_counter()-t_m:.1f}s) "
                f"EDM={metrics['edm']['auroc']}/{metrics['edm']['fpr95']} | "
                f"JE+={metrics['joint_energy_pos']['auroc']}/{metrics['joint_energy_pos']['fpr95']} | "
                f"Maha={metrics['mahalanobis']['auroc']}/{metrics['mahalanobis']['fpr95']} | "
                f"ODIN_std={metrics['odin_std']['auroc']}/{metrics['odin_std']['fpr95']}",
                flush=True,
            )

            if seed == 42:
                t_b = time.perf_counter()
                print(f"  Running stratified paired bootstrap (B=1000) for {mode}...", flush=True)
                results[mode]["bootstrap_seed42_vs_edm"] = stratified_paired_bootstrap_batch(
                    y_ood, scores, bootstrap_targets, B=1000, seed=2026
                )
                print(f"  Bootstrap ({mode}) done in {time.perf_counter()-t_b:.1f}s", flush=True)
                if mode == "d4_tta":
                    results[mode]["seed42_curves"] = export_seed42_curves(y_ood, scores, n_pts=200, n_bins=60)

    # Aggregate 3-seed Mean ± Std
    for mode in ["d4_tta", "single_pass"]:
        summary = {}
        for m in method_names:
            summary[m] = {}
            for k in ["auroc", "aupr", "fpr95"]:
                vals = [s["metrics"][m][k] for s in results[mode]["per_seed"]]
                summary[m][k] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1)), 4),
                }
        results[mode]["summary"] = summary

    results["total_runtime_sec"] = round(time.perf_counter() - t_start, 1)
    out_path = OUT_DIR / "v3_ood_baselines.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE] Saved {out_path} in {results['total_runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
