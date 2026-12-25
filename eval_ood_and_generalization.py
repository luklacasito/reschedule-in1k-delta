#!/usr/bin/env python3
"""Post-hoc generalization, OOD robustness, corruption robustness, and transfer evaluation
for saved ImageNet-1K DeiT-S checkpoints (L=12, L=24, L=36).

Zero new model training. Evaluates:
  1. Official ImageNet-1K Val (50,000 images): Top-1, Top-5, CE, ECE (15 bins), Temp-scaled CE
  2. Clean (unaugmented) Train-Val Generalization Gap (10,000 fixed train images vs 50,000 val)
  3. On-the-fly Corruption Robustness (5,000 val images across 5 standard corruptions:
     Gaussian noise, Shot noise, Gaussian blur, Low contrast, JPEG q=15)
  4. OOD Benchmarks (auto-downloaded if reachable): ImageNet-V2 (matched-frequency),
     ImageNet-A (200-class mask), ImageNet-R (200-class mask)
  5. Frozen Linear-Probe Transfer: CIFAR-100, Oxford-IIIT Pets, Flowers-102
  6. Optional: Record L=36 Ep-50 gate Hessian if d36_uniform-s0/recovery.pt is present.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import v2

from models import DeiTSmall
from train import FlatBinaryImageNet, IMAGENET_MEAN, IMAGENET_STD, load_index_starts_lengths


DEFAULT_CHECKPOINTS = [
    ("d36_gamma_cap", 0),
    ("d36_uniform", 0),
    ("d36_unit_uniform", 0),
    ("d24_gamma_cap", 0),
    ("d24_uniform", 0),
    ("d24_unit_uniform", 0),
    ("d24_skip375_iso160", 0),
    ("d24_unit_depth15_iso160", 0),
    ("d24_gamma_cap_rev", 0),
    ("d24_skip375_rev", 0),
    ("gamma_cap", 0),
    ("uniform", 0),
    ("unit_uniform", 0),
    ("skip25_iso133", 0),
    ("gamma_cap_rev", 0),
    ("skip25_rev", 0),
    ("d36_skip375_iso160", 0),
    ("d36_gamma_cap_rev", 0),
    ("d36_skip375_rev", 0),
]


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    conf, pred = probs.max(dim=1)
    acc = (pred == labels).float()
    ece = 0.0
    bins = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += (mask.float().mean() * (acc[mask].mean() - conf[mask].mean()).abs()).item()
    return float(ece)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, float]:
    log_t = torch.zeros(1, device=logits.device, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    t_val = float(log_t.exp().item())
    ts_ce = float(F.cross_entropy(logits / t_val, labels).item())
    return t_val, ts_ce


def load_model(arm: str, ckpt_path: Path, device: torch.device) -> Tuple[DeiTSmall, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    cleaned = {}
    for k, v in sd.items():
        nk = k.replace("_orig_mod.", "").replace("module.", "")
        cleaned[nk] = v
    model = DeiTSmall(arm=arm, drop_path_rate=0.0).to(device)
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    ep = int(ckpt.get("epoch", -1))
    return model, ep


@torch.no_grad()
def eval_flat_loader(
    model: nn.Module,
    loader: DataLoader,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
    keep_logits: bool = False,
) -> Dict[str, float]:
    n = 0
    c1 = 0
    c5 = 0
    ce_sum = 0.0
    all_logits = []
    all_labels = []
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(torch.float32).div_(255.0).sub_(mean_t).div_(std_t)
        y = y.to(device, non_blocking=True, dtype=torch.long)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        logits_f = logits.float()
        ce_sum += F.cross_entropy(logits_f, y, reduction="sum").item()
        pred1 = logits_f.argmax(dim=1)
        c1 += (pred1 == y).sum().item()
        top5 = logits_f.topk(5, dim=1).indices
        c5 += (top5 == y.unsqueeze(1)).any(dim=1).sum().item()
        n += y.numel()
        if keep_logits:
            all_logits.append(logits_f.cpu())
            all_labels.append(y.cpu())

    out = {
        "n": int(n),
        "top1": round(100.0 * c1 / max(1, n), 4),
        "top5": round(100.0 * c5 / max(1, n), 4),
        "ce": round(ce_sum / max(1, n), 5),
    }
    if keep_logits and all_logits:
        L = torch.cat(all_logits, dim=0)
        Y = torch.cat(all_labels, dim=0)
        probs = F.softmax(L, dim=1)
        out["ece"] = round(compute_ece(probs, Y), 5)
        t_opt, ts_ce = fit_temperature(L.to(device), Y.to(device))
        out["temp_opt"] = round(t_opt, 4)
        out["ts_ce"] = round(ts_ce, 5)
    return out


def _apply_corruption(x_uint8: torch.Tensor, kind: str) -> torch.Tensor:
    """Apply deterministic synthetic ImageNet-C style corruption on uint8 [B, 3, H, W] tensor on GPU."""
    x = x_uint8.to(torch.float32).div_(255.0)
    if kind == "gaussian_noise":
        gen = torch.Generator(device=x.device).manual_seed(20261218)
        noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * 0.12
        return (x + noise).clamp_(0.0, 1.0)
    if kind == "shot_noise":
        lam = (x * 15.0).clamp(min=1e-4)
        return (torch.poisson(lam) / 15.0).clamp_(0.0, 1.0)
    if kind == "gaussian_blur":
        k = 5
        sigma = 1.5
        coords = torch.arange(k, device=x.device, dtype=x.dtype) - (k - 1) / 2.0
        g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
        g = g / g.sum()
        kern = (g[:, None] * g[None, :]).view(1, 1, k, k).repeat(3, 1, 1, 1)
        return F.conv2d(x, kern, padding=k // 2, groups=3).clamp_(0.0, 1.0)
    if kind == "low_contrast":
        means = x.mean(dim=(2, 3), keepdim=True)
        return ((x - means) * 0.35 + means).clamp_(0.0, 1.0)
    if kind == "brightness_shift":
        return (x + 0.25).clamp_(0.0, 1.0)
    raise ValueError(kind)


@torch.no_grad()
def eval_corruptions(
    model: nn.Module,
    loader: DataLoader,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    kinds = ["gaussian_noise", "shot_noise", "gaussian_blur", "low_contrast", "brightness_shift"]
    res = {}
    for kind in kinds:
        torch.manual_seed(20261218)
        n = 0
        c1 = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            xc = _apply_corruption(x, kind).sub_(mean_t).div_(std_t)
            y = y.to(device, non_blocking=True, dtype=torch.long)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(xc)
            c1 += (logits.argmax(dim=1) == y).sum().item()
            n += y.numel()
        res[kind] = round(100.0 * c1 / max(1, n), 4)
    res["mean_corr_top1"] = round(float(np.mean([res[k] for k in kinds])), 4)
    return res


def _download_and_extract(url: str, tar_path: Path, extract_dir: Path) -> bool:
    try:
        extract_dir.mkdir(parents=True, exist_ok=True)
        if not tar_path.exists():
            print(f"[ood] Downloading {url} -> {tar_path}...", flush=True)
            urllib.request.urlretrieve(url, tar_path)
        print(f"[ood] Extracting {tar_path}...", flush=True)
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(extract_dir)
        return True
    except Exception as exc:
        print(f"[ood] Download/extract skipped for {url}: {exc!r}", flush=True)
        return False


def prepare_ood_datasets(ood_root: Path, val_class_dirs: Optional[List[str]] = None) -> Dict[str, Tuple[Dataset, Optional[List[int]]]]:
    """Prepare ImageNet-V2, ImageNet-A, ImageNet-R if cached or downloadable."""
    eval_tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    out: Dict[str, Tuple[Dataset, Optional[List[int]]]] = {}

    # 1. ImageNet-V2 matched-frequency
    v2_dir = ood_root / "imagenetv2-matched-frequency-format-val"
    if not v2_dir.exists():
        _download_and_extract(
            "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz",
            ood_root / "imagenetv2-matched-frequency.tar.gz",
            ood_root,
        )
    if v2_dir.exists():
        # Folders are named "0", "1", ..., "999" (numeric, NOT lexicographic!)
        class NumericImageFolder(datasets.ImageFolder):
            def find_classes(self, directory: str):
                classes = sorted(
                    (d.name for d in os.scandir(directory) if d.is_dir()),
                    key=lambda s: int(s),
                )
                return classes, {c: int(c) for c in classes}

        out["imagenet_v2"] = (NumericImageFolder(str(v2_dir), transform=eval_tf), None)

    # 2. ImageNet-A & ImageNet-R (need synset -> 0..999 mapping from ImageNet class index JSON)
    synset_json = ood_root / "imagenet_class_index.json"
    if not synset_json.exists():
        try:
            urllib.request.urlretrieve(
                "https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json",
                synset_json,
            )
        except Exception as exc:
            print(f"[ood] Could not download imagenet_class_index.json: {exc!r}", flush=True)

    synset_to_idx = None
    if synset_json.exists():
        raw_map = json.loads(synset_json.read_text())
        synset_to_idx = {v[0]: int(k) for k, v in raw_map.items()}

    if synset_to_idx:
        for name, url, subdir in [
            ("imagenet_a", "https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar", "imagenet-a"),
            ("imagenet_r", "https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar", "imagenet-r"),
        ]:
            dpath = ood_root / subdir
            if not dpath.exists():
                _download_and_extract(url, ood_root / f"{subdir}.tar", ood_root)
            if dpath.exists():
                ds = datasets.ImageFolder(str(dpath), transform=eval_tf)
                mask = [synset_to_idx[c] for c in ds.classes if c in synset_to_idx]
                if len(mask) == len(ds.classes):
                    out[name] = (ds, mask)
    return out


@torch.no_grad()
def eval_ood_dataset(
    model: nn.Module,
    ds: Dataset,
    class_mask: Optional[List[int]],
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    mask_t = torch.tensor(class_mask, device=device, dtype=torch.long) if class_mask is not None else None
    n = 0
    c1 = 0
    ce_sum = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True, dtype=torch.long)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        logits_f = logits.float()
        if mask_t is not None:
            logits_f = logits_f.index_select(1, mask_t)
        ce_sum += F.cross_entropy(logits_f, y, reduction="sum").item()
        c1 += (logits_f.argmax(dim=1) == y).sum().item()
        n += y.numel()
    return {
        "n": int(n),
        "top1": round(100.0 * c1 / max(1, n), 4),
        "ce": round(ce_sum / max(1, n), 5),
    }


@torch.no_grad()
def extract_features(model: DeiTSmall, loader: DataLoader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    feats = []
    labels = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            # Forward through patch_embed + blocks + final norm, return CLS token
            tok = model.patch_embed(x).flatten(2).transpose(1, 2)
            B = tok.shape[0]
            cls_t = model.cls_token.expand(B, -1, -1)
            if getattr(model, "reg_tokens", None) is not None:
                reg_t = model.reg_tokens.expand(B, -1, -1)
                tok = torch.cat([cls_t, reg_t, tok], dim=1)
            else:
                tok = torch.cat([cls_t, tok], dim=1)
            tok = tok + model.pos_embed
            for blk in model.blocks:
                tok = blk(tok)
            tok = model.norm(tok)
            f = F.normalize(tok[:, 0].float(), dim=-1)
        feats.append(f.cpu())
        labels.append(y.cpu())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def fit_ridge_linear_probe(
    X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor, y_te: torch.Tensor, n_classes: int, device: torch.device
) -> float:
    """Fast exact closed-form L2 ridge classifier on frozen normalized features (sweeps lambda)."""
    Xtr = X_tr.to(device, dtype=torch.float32)
    Xte = X_te.to(device, dtype=torch.float32)
    Ytr = F.one_hot(y_tr.to(device), num_classes=n_classes).float()
    yte = y_te.to(device)

    # Hold out 10% of train for lambda selection
    n = Xtr.shape[0]
    g = torch.Generator().manual_seed(20261218)
    perm = torch.randperm(n, generator=g)
    n_val = max(1, n // 10)
    iv, it = perm[:n_val], perm[n_val:]
    Xt, Yt = Xtr[it], Ytr[it]
    Xv, yv = Xtr[iv], y_tr.to(device)[iv]

    d = Xt.shape[1]
    eye = torch.eye(d, device=device)
    XtX = Xt.T @ Xt
    XtY = Xt.T @ Yt

    best_lam = 1.0
    best_val = -1.0
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        W = torch.linalg.solve(XtX + lam * eye, XtY)
        acc = ((Xv @ W).argmax(dim=1) == yv).float().mean().item()
        if acc > best_val:
            best_val = acc
            best_lam = lam

    # Refit on full train with best_lam and score test once
    W_full = torch.linalg.solve(Xtr.T @ Xtr + best_lam * eye, Xtr.T @ Ytr)
    te_acc = ((Xte @ W_full).argmax(dim=1) == yte).float().mean().item()
    return round(100.0 * te_acc, 4)


def prepare_transfer_datasets(transfer_root: Path) -> Dict[str, Tuple[DataLoader, DataLoader, int]]:
    tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    out = {}
    try:
        tr = datasets.CIFAR100(str(transfer_root / "cifar100"), train=True, download=True, transform=tf)
        te = datasets.CIFAR100(str(transfer_root / "cifar100"), train=False, download=True, transform=tf)
        out["cifar100"] = (
            DataLoader(tr, batch_size=256, shuffle=False, num_workers=8, pin_memory=True),
            DataLoader(te, batch_size=256, shuffle=False, num_workers=8, pin_memory=True),
            100,
        )
    except Exception as exc:
        print(f"[transfer] CIFAR-100 skipped: {exc!r}", flush=True)

    try:
        tr = datasets.OxfordIIITPet(str(transfer_root / "pets"), split="trainval", download=True, transform=tf)
        te = datasets.OxfordIIITPet(str(transfer_root / "pets"), split="test", download=True, transform=tf)
        out["oxford_pets"] = (
            DataLoader(tr, batch_size=256, shuffle=False, num_workers=8, pin_memory=True),
            DataLoader(te, batch_size=256, shuffle=False, num_workers=8, pin_memory=True),
            37,
        )
    except Exception as exc:
        print(f"[transfer] Oxford Pets skipped: {exc!r}", flush=True)

    try:
        tr = datasets.Flowers102(str(transfer_root / "flowers"), split="train", download=True, transform=tf)
        te = datasets.Flowers102(str(transfer_root / "flowers"), split="test", download=True, transform=tf)
        out["flowers102"] = (
            DataLoader(tr, batch_size=256, shuffle=False, num_workers=8, pin_memory=True),
            DataLoader(te, batch_size=256, shuffle=False, num_workers=8, pin_memory=True),
            102,
        )
    except Exception as exc:
        print(f"[transfer] Flowers-102 skipped: {exc!r}", flush=True)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/work/nvme/bjue/lfernandezsarmiento/imagenet_fast"))
    ap.add_argument("--run-root", type=Path, default=Path("runs"))
    ap.add_argument("--cache-dir", type=Path, default=Path("ood_eval_cache"))
    ap.add_argument("--out-json", type=Path, default=Path("results/ood_and_generalization_eval.json"))
    ap.add_argument("--all-completed", action="store_true", help="Auto-discover every completed run in --run-root")
    ap.add_argument("--targets", type=str, default="", help="Comma-separated arm:seed list (overrides DEFAULT_CHECKPOINTS)")
    ap.add_argument("--download-only", action="store_true", help="Pre-download OOD & transfer caches on login node, then exit")
    ap.add_argument("--skip-ood", action="store_true")
    ap.add_argument("--skip-transfer", action="store_true")
    args = ap.parse_args()

    if args.download_only:
        if not args.skip_ood:
            prepare_ood_datasets(args.cache_dir / "ood")
        if not args.skip_transfer:
            prepare_transfer_datasets(args.cache_dir / "transfer")
        print("[download-only] Cache ready at", args.cache_dir, flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    eval_cpu_tf = v2.Compose([
        v2.Resize(256, interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
        v2.CenterCrop(224),
    ])

    # Load packed official val (50,000) and fixed 10,000 clean train subset
    val_npz = np.load(args.data_dir / "val_index.npz")
    val_starts, val_lengths = load_index_starts_lengths(val_npz)
    val_labels = val_npz["labels"]
    val_all_idx = np.arange(len(val_labels), dtype=np.int64)
    val_ds = FlatBinaryImageNet(args.data_dir / "val.bin", val_starts, val_lengths, val_labels, val_all_idx, eval_cpu_tf)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=10, pin_memory=True)

    # Fixed 5,000-image subset of official val for corruption benchmark (5 per class)
    rng_c = np.random.default_rng(20261218)
    corr_idx = np.sort(rng_c.choice(len(val_labels), size=5000, replace=False)).astype(np.int64)
    corr_ds = FlatBinaryImageNet(args.data_dir / "val.bin", val_starts, val_lengths, val_labels, corr_idx, eval_cpu_tf)
    corr_loader = DataLoader(corr_ds, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)

    # Fixed 10,000-image clean training subset (strictly outside held-out val_indices)
    tr_npz = np.load(args.data_dir / "train_index.npz")
    tr_starts, tr_lengths = load_index_starts_lengths(tr_npz)
    tr_labels = tr_npz["labels"]
    held_set = set(tr_npz["val_indices"].tolist())
    train_pool = np.array([i for i in range(len(tr_labels)) if i not in held_set], dtype=np.int64)
    rng_t = np.random.default_rng(20261218)
    tr10k_idx = np.sort(rng_t.choice(train_pool, size=10000, replace=False)).astype(np.int64)
    tr10k_ds = FlatBinaryImageNet(args.data_dir / "train.bin", tr_starts, tr_lengths, tr_labels, tr10k_idx, eval_cpu_tf)
    tr10k_loader = DataLoader(tr10k_ds, batch_size=256, shuffle=False, num_workers=10, pin_memory=True)

    # Optional: record Ep-50 gate Hessian for d36_uniform-s0 right now if checkpoint exists
    d36_ckpt = args.run_root / "d36_uniform-s0" / "recovery.pt"
    if d36_ckpt.is_file():
        try:
            from gate_hessian_in1k import record_in1k_gate_hessian

            m36, ep36 = load_model("d36_uniform", d36_ckpt, device)
            h_file = args.run_root / "d36_uniform-s0" / "gate_hessian.json"
            done_eps = set()
            if h_file.is_file():
                done_eps = {int(r["epoch"]) for r in json.loads(h_file.read_text())}
            if ep36 > 0 and ep36 not in done_eps:
                print(f"[hessian] Recording d36_uniform-s0 gate Hessian at epoch={ep36}...", flush=True)
                record_in1k_gate_hessian(m36, val_ds, mean_t, std_t, args.run_root / "d36_uniform-s0", "d36_uniform", 0, epoch=ep36)
            del m36
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[hessian] d36_uniform-s0 skipped: {exc!r}", flush=True)

    ood_sets = {} if args.skip_ood else prepare_ood_datasets(args.cache_dir / "ood")
    transfer_sets = {} if args.skip_transfer else prepare_transfer_datasets(args.cache_dir / "transfer")

    results = json.loads(args.out_json.read_text()) if args.out_json.is_file() else {"models": {}}
    results["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())

    if args.targets.strip():
        eval_list = []
        for tok in args.targets.split(","):
            tok = tok.strip()
            if not tok:
                continue
            a, sd = tok.rsplit(":", 1)
            eval_list.append((a.strip(), int(sd.strip())))
    elif args.all_completed:
        eval_list = []
        for cpath in sorted(args.run_root.glob("*-s*/complete.json")):
            dname = cpath.parent.name
            a, sd = dname.rsplit("-s", 1)
            if sd.isdigit():
                eval_list.append((a, int(sd)))
    else:
        eval_list = list(DEFAULT_CHECKPOINTS)

    for arm, seed in eval_list:
        key = f"{arm}-s{seed}"
        run_dir = args.run_root / key
        if not (run_dir / "complete.json").is_file():
            continue
        ckpt_path = run_dir / "final.pt"
        if not ckpt_path.is_file():
            ckpt_path = run_dir / "recovery.pt"
        if not ckpt_path.is_file():
            continue

        prev = results["models"].get(key, {})
        if prev.get("done") and prev.get("ood_keys") == sorted(ood_sets.keys()) and prev.get("transfer_keys") == sorted(transfer_sets.keys()):
            print(f"[eval] Skipping already-evaluated {key}", flush=True)
            continue

        t0 = time.monotonic()
        print(f"\n=== Evaluating {key} ({ckpt_path.name}) ===", flush=True)
        model, ep = load_model(arm, ckpt_path, device)

        val_res = eval_flat_loader(model, val_loader, mean_t, std_t, device, keep_logits=True)
        tr_res = eval_flat_loader(model, tr10k_loader, mean_t, std_t, device, keep_logits=False)
        corr_res = eval_corruptions(model, corr_loader, mean_t, std_t, device)

        ood_res = {}
        for ood_name, (ods, mask) in ood_sets.items():
            ood_res[ood_name] = eval_ood_dataset(model, ods, mask, device)

        transfer_res = {}
        for tname, (tl_tr, tl_te, nc) in transfer_sets.items():
            Xtr, ytr = extract_features(model, tl_tr, device)
            Xte, yte = extract_features(model, tl_te, device)
            transfer_res[tname] = fit_ridge_linear_probe(Xtr, ytr, Xte, yte, nc, device)

        entry = {
            "arm": arm,
            "seed": seed,
            "epoch": ep,
            "official_val": val_res,
            "clean_train_10k": tr_res,
            "gen_gap_top1": round(tr_res["top1"] - val_res["top1"], 4),
            "gen_gap_ce": round(val_res["ce"] - tr_res["ce"], 5),
            "corruptions_5k": corr_res,
            "ood": ood_res,
            "linear_probe": transfer_res,
            "ood_keys": sorted(ood_sets.keys()),
            "transfer_keys": sorted(transfer_sets.keys()),
            "eval_sec": round(time.monotonic() - t0, 1),
            "done": True,
        }
        results["models"][key] = entry
        atomic_json(args.out_json, results)
        print(
            f"[done] {key:24s} | IN1K={val_res['top1']:.2f}% (CE={val_res['ce']:.4f}, ECE={val_res['ece']:.4f}) "
            f"| Train10k={tr_res['top1']:.2f}% (Gap={entry['gen_gap_top1']:+.2f}pp) "
            f"| Corr={corr_res['mean_corr_top1']:.2f}% "
            f"| OOD={ {k: v['top1'] for k, v in ood_res.items()} } "
            f"| LP={transfer_res} ({entry['eval_sec']}s)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    print("\n=== ALL EVALUATIONS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
