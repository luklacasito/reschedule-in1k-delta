"""Hopper GH200-optimized ImageNet-1K DeiT-S trainer (100 epochs, strict train/val/locked-test).

Optimizations stacked (all mathematically faithful to DeiT-S):
  1. Native FlashAttention-2 via F.scaled_dot_product_attention
  2. torch.compile(model)
  3. True single-pass batch_size=512 (zero grad-accum overhead on 120GB GH200)
  4. Fused AdamW + BF16 autocast + TF32 high + channels_last input
  5. Flat /work/nvme/bjue binary JPEG store (os.pread + C++ torchvision.io.decode_jpeg)
     with 16 Grace CPU workers, persistent_workers, prefetch_factor=4, pin_memory
  6. Batched GPU-side Normalize, MixUp(0.8)/CutMix(1.0), and RandomErasing(0.25)
  7. Atomic epoch-boundary checkpointing + wall-time safety stop + locked official test barrier
"""
from __future__ import annotations

import os
# Force GNU g++/gcc for TorchInductor on Cray/DeltaAI (Cray `CC` wrapper breaks -x c++-header PCH)
os.environ["CXX"] = "g++"
os.environ["CC"] = "gcc"

import argparse
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import random
import shutil
import time
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image, decode_jpeg
from torchvision.transforms import v2

from models import DeiTSmall, count_block_flops_and_params


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def decode_rgb_bytes(raw: bytes) -> torch.Tensor:
    """Fast C++ JPEG decode with automatic PNG/GIF/CMYK fallback for ImageNet-1K."""
    if len(raw) >= 2 and raw[0] == 0xFF and raw[1] == 0xD8:
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        try:
            return decode_jpeg(buf, mode=ImageReadMode.RGB)
        except RuntimeError:
            pass
    else:
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        try:
            return decode_image(buf, mode=ImageReadMode.RGB)
        except RuntimeError:
            pass
    with Image.open(io.BytesIO(raw)) as pil_img:
        arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class FlatBinaryImageNet(Dataset):
    """Zero-metadata-overhead ImageNet reader over a contiguous JPEG binary blob."""

    def __init__(
        self,
        bin_path: Path,
        starts: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        transform,
    ):
        self.bin_path = str(bin_path)
        self.starts = starts
        self.lengths = lengths
        self.labels = labels
        self.indices = indices
        self.transform = transform
        self._fd: Optional[int] = None

    def _get_fd(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.bin_path, os.O_RDONLY)
        return self._fd

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int):
        idx = int(self.indices[pos])
        start = int(self.starts[idx])
        length = int(self.lengths[idx])
        raw = os.pread(self._get_fd(), length, start)
        img = decode_rgb_bytes(raw)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])

    def __del__(self):
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass


def load_index_starts_lengths(npz) -> tuple[np.ndarray, np.ndarray]:
    """Support both starts+lengths and offsets index schemas."""
    if "starts" in npz and "lengths" in npz:
        return npz["starts"], npz["lengths"]
    offsets = npz["offsets"]
    return offsets[:-1], np.diff(offsets)


def maybe_stage_to_local_nvme(data_dir: Path, max_wall_sec: float) -> Path:
    """Stage binary blobs onto node-local PCIe NVMe (/tmp) on Delta x86 to eliminate TCP Lustre pread stalls."""
    if platform.machine() != "x86_64" or max_wall_sec < 2000.0 or str(data_dir).startswith("/tmp"):
        return data_dir
    try:
        free_bytes = shutil.disk_usage("/tmp").free
        if free_bytes < 200 * (1024 ** 3):
            return data_dir
        stage_dir = Path(f"/tmp/in1k_fast_{os.getuid()}")
        stage_dir.mkdir(parents=True, exist_ok=True)
        lock_path = Path(f"/tmp/in1k_fast_{os.getuid()}.lock")
        req_files = ["train_index.npz", "val_index.npz", "val.bin", "train.bin", "READY.json"]
        t0 = time.monotonic()
        copied_bytes = 0
        with open(lock_path, "w") as lfp:
            fcntl.flock(lfp.fileno(), fcntl.LOCK_EX)
            for fname in req_files:
                src = data_dir / fname
                if not src.exists():
                    continue
                dst = stage_dir / fname
                src_sz = src.stat().st_size
                if dst.exists() and dst.stat().st_size == src_sz:
                    continue
                tmp_dst = stage_dir / f"{fname}.tmp.{os.getpid()}"
                try:
                    with open(src, "rb") as fsrc, open(tmp_dst, "wb") as fdst:
                        shutil.copyfileobj(fsrc, fdst, length=32 << 20)
                    tmp_dst.replace(dst)
                    copied_bytes += src_sz
                finally:
                    tmp_dst.unlink(missing_ok=True)
        dt = time.monotonic() - t0
        if copied_bytes > 0:
            print(f"[stage] Staged {copied_bytes / (1024**3):.1f} GiB to local NVMe {stage_dir} in {dt:.1f}s", flush=True)
        else:
            print(f"[stage] Reusing warm local NVMe {stage_dir} (verified in {dt:.2f}s)", flush=True)
        return stage_dir
    except Exception as exc:
        print(f"[stage] Falling back to {data_dir} ({exc})", flush=True)
        return data_dir


def random_erasing_per_image(
    x: torch.Tensor,
    p: float = 0.25,
    scale: tuple[float, float] = (0.02, 0.33),
    ratio: tuple[float, float] = (0.3, 3.3),
    value: float = 0.0,
) -> torch.Tensor:
    """Vectorized per-image RandomErasing on GPU [B, C, H, W] matching standard DeiT-S."""
    if p <= 0.0:
        return x
    B, _, H, W = x.shape
    device = x.device
    active = torch.rand(B, device=device) < p
    area = float(H * W)
    log_r0, log_r1 = math.log(ratio[0]), math.log(ratio[1])
    target_area = area * (scale[0] + (scale[1] - scale[0]) * torch.rand(B, device=device))
    aspect = torch.exp(log_r0 + (log_r1 - log_r0) * torch.rand(B, device=device))
    eh = torch.round(torch.sqrt(target_area * aspect)).long().clamp(1, H)
    ew = torch.round(torch.sqrt(target_area / aspect)).long().clamp(1, W)
    # Sample top-left coordinates uniformly in [0, H - eh] and [0, W - ew]
    top = (torch.rand(B, device=device) * (H - eh + 1).float()).long()
    left = (torch.rand(B, device=device) * (W - ew + 1).float()).long()
    rows = torch.arange(H, device=device).view(1, H, 1)
    cols = torch.arange(W, device=device).view(1, 1, W)
    mask = (
        active.view(B, 1, 1)
        & (rows >= top.view(B, 1, 1))
        & (rows < (top + eh).view(B, 1, 1))
        & (cols >= left.view(B, 1, 1))
        & (cols < (left + ew).view(B, 1, 1))
    )
    return x.masked_fill(mask.unsqueeze(1), value)


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name or "pos_embed" in name or "cls_token" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8, fused=torch.cuda.is_available())


def cosine_lr(epoch: int, total_epochs: int, peak_lr: float, warmup_epochs: int = 5, min_lr: float = 1e-5) -> float:
    if epoch < warmup_epochs:
        return peak_lr * float(epoch + 1) / float(warmup_epochs)
    prog = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, mean_t: torch.Tensor, std_t: torch.Tensor, device: torch.device):
    model.eval()
    ce_sum = 0.0
    correct1 = 0
    correct5 = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(torch.float32).div_(255.0).sub_(mean_t).div_(std_t)
        y = y.to(device, non_blocking=True, dtype=torch.long)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x).float()
        ce_sum += F.cross_entropy(logits, y, reduction="sum").item()
        _, top5 = logits.topk(5, dim=1)
        correct1 += (top5[:, 0] == y).sum().item()
        correct5 += (top5 == y.unsqueeze(1)).any(dim=1).sum().item()
        total += y.size(0)
    return {
        "ce": ce_sum / total,
        "top1": 100.0 * correct1 / total,
        "top5": 100.0 * correct5 / total,
        "n": total,
    }


def train_arm(
    arm: str,
    seed: int,
    data_dir: Path,
    run_root: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    num_workers: int,
    use_compile: bool,
    max_wall_sec: float,
) -> None:
    run_dir = run_root / f"{arm}-s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    complete_path = run_dir / "complete.json"
    if complete_path.exists():
        print(f"[in1k] {arm}-s{seed} already complete.", flush=True)
        return

    locks_dir = run_root / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_fp = open(locks_dir / f"{arm}-s{seed}.lock", "w")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[in1k] {arm}-s{seed} locked by another worker; skipping.", flush=True)
        lock_fp.close()
        return

    try:
        t_job0 = time.monotonic()
        data_dir = maybe_stage_to_local_nvme(data_dir, max_wall_sec)
        if hasattr(os, "sched_getaffinity"):
            n_avail = len(os.sched_getaffinity(0))
            if platform.machine() == "x86_64":
                num_workers = max(num_workers, min(15, max(4, n_avail - 1)))
            else:
                # Grace ARM (72 cores/GH200): saturate JPEG decode + crop with up to 48 workers
                num_workers = max(num_workers, min(48, max(8, n_avail - 6)))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        idx_npz = np.load(data_dir / "train_index.npz")
        starts, lengths = load_index_starts_lengths(idx_npz)
        labels = idx_npz["labels"]
        val_indices = idx_npz["val_indices"]
        val_set = set(int(i) for i in val_indices.tolist())
        train_indices = np.array([i for i in range(len(labels)) if i not in val_set], dtype=np.int64)
        assert len(train_indices) == 1231167 and len(val_indices) == 50000

        # Fast CPU decode+bilinear crop to uint8 [3, 224, 224];
        # HFlip + RandAugment + Normalize + MixUp/CutMix + RandomErasing run batched on GPU!
        train_cpu_tf = v2.Compose([
            v2.RandomResizedCrop(224, interpolation=v2.InterpolationMode.BILINEAR, antialias=True),
        ])
        train_gpu_tf = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandAugment(num_ops=2, magnitude=9),
        ])
        val_cpu_tf = v2.Compose([
            v2.Resize(256, interpolation=v2.InterpolationMode.BILINEAR, antialias=True),
            v2.CenterCrop(224),
        ])

        train_ds = FlatBinaryImageNet(data_dir / "train.bin", starts, lengths, labels, train_indices, train_cpu_tf)
        val_ds = FlatBinaryImageNet(data_dir / "train.bin", starts, lengths, labels, val_indices, val_cpu_tf)

        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        raw_model = DeiTSmall(arm=arm, drop_path_rate=0.1).to(device)
        n_params = sum(p.numel() for p in raw_model.parameters())
        stats = count_block_flops_and_params(raw_model.spec)
        print(
            f"[in1k] Arm={arm} seed={seed} workers={num_workers} | total_params={n_params/1e6:.3f}M | "
            f"block_params={stats['block_params']/1e6:.3f}M | block_gflops={stats['block_gflops']:.3f} | "
            f"heads={raw_model.spec['heads']} | mlps={raw_model.spec['mlp_dims']}",
            flush=True,
        )

        opt = build_optimizer(raw_model, lr=lr, weight_decay=weight_decay)
        rec_path = run_dir / "recovery.pt"
        start_epoch = 0
        history: List[Dict] = []
        if rec_path.exists():
            ckpt = torch.load(rec_path, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            start_epoch = int(ckpt["epoch"])
            history = list(ckpt["history"])
            if "epochs" in ckpt and int(ckpt["epochs"]) != epochs:
                print(
                    f"[schedule-guard] Locking epochs={int(ckpt['epochs'])} from checkpoint "
                    f"(overriding CLI --epochs={epochs}) for {arm}-s{seed}",
                    flush=True,
                )
                epochs = int(ckpt["epochs"])
            if "lr" in ckpt and abs(float(ckpt["lr"]) - lr) > 1e-9:
                print(
                    f"[schedule-guard] Locking lr={float(ckpt['lr']):.2e} from checkpoint "
                    f"(overriding CLI --lr={lr:.2e}) for {arm}-s{seed}",
                    flush=True,
                )
                lr = float(ckpt["lr"])
            if "global_batch_size" in ckpt and int(ckpt["global_batch_size"]) != batch_size:
                raise ValueError(
                    f"[schedule-guard] Batch size mismatch on resume for {arm}-s{seed}: "
                    f"ckpt={ckpt['global_batch_size']} vs CLI={batch_size}"
                )
            if start_epoch >= 6 and history and "lr" in history[-1]:
                prev_lr = float(history[-1]["lr"])
                next_lr = cosine_lr(start_epoch, epochs, peak_lr=lr, warmup_epochs=5, min_lr=1e-5)
                if prev_lr > 0 and abs(next_lr - prev_lr) / prev_lr > 0.15:
                    raise ValueError(
                        f"[schedule-guard] Cosine LR discontinuity on resume for {arm}-s{seed} "
                        f"at ep {start_epoch}: prev_lr={prev_lr:.2e} -> next_lr={next_lr:.2e} (epochs={epochs})"
                    )
            print(f"[in1k] Resumed {arm}-s{seed} from epoch {start_epoch}/{epochs}", flush=True)

        model = torch.compile(raw_model) if (use_compile and device.type == "cuda") else raw_model
        from models import collect_layer_diagnostics, init_wandb_run, log_wandb_metrics
        wb_run = init_wandb_run(
            project="imagenet1k-deits-residual-gates",
            run_id=f"in1k_{arm}_s{seed}",
            name=f"{arm}-s{seed}",
            config={"arm": arm, "seed": seed, "epochs": epochs, "global_batch_size": batch_size, "lr": lr, "weight_decay": weight_decay, "block_gflops": stats["block_gflops"], "total_params": n_params},
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=max(4, num_workers // 2),
            pin_memory=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=2 if num_workers > 0 else None,
        )

        mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        mix_fn = v2.RandomChoice([
            v2.MixUp(alpha=0.8, num_classes=1000),
            v2.CutMix(alpha=1.0, num_classes=1000),
        ])

        # Persistent train loader with epoch-seeded sampler (avoids respawning workers every epoch)
        gen = torch.Generator()
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=4 if num_workers > 0 else None,
            generator=gen,
        )
        for epoch in range(start_epoch, epochs):
            ep_t0 = time.monotonic()
            gen.manual_seed(seed * 10000 + epoch)
            torch.manual_seed(seed * 10000 + epoch)
            np.random.seed(seed * 10000 + epoch)
            random.seed(seed * 10000 + epoch)

            cur_lr = cosine_lr(epoch, epochs, peak_lr=lr, warmup_epochs=5, min_lr=1e-5)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            model.train()
            loss_sum = torch.zeros((), device=device, dtype=torch.float64)
            n_steps = 0
            for x, y in train_loader:
                x = train_gpu_tf(x.to(device, non_blocking=True)).to(torch.float32).div_(255.0).sub_(mean_t).div_(std_t)
                y = y.to(device, non_blocking=True, dtype=torch.long)
                x, y_soft = mix_fn(x, y)
                x = random_erasing_per_image(x, p=0.25, value=0.0)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y_soft, label_smoothing=0.1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                opt.step()

                loss_sum += loss.detach().to(torch.float64)
                n_steps += 1

            train_obj = float(loss_sum.item()) / max(1, n_steps)
            val_m = evaluate(model, val_loader, mean_t, std_t, device)
            ep_sec = time.monotonic() - ep_t0
            row = {
                "epoch": epoch + 1,
                "lr": cur_lr,
                "train_obj": round(train_obj, 5),
                "val_ce": round(val_m["ce"], 5),
                "val_top1": round(val_m["top1"], 3),
                "val_top5": round(val_m["top5"], 3),
                "sec": round(ep_sec, 2),
            }
            history.append(row)
            print(
                f"[ep] {arm} s{seed} {epoch+1:3d}/{epochs} | val_ce={row['val_ce']:.4f} "
                f"top1={row['val_top1']:.2f}% top5={row['val_top5']:.2f}% | "
                f"train={row['train_obj']:.4f} lr={cur_lr:.2e} ({ep_sec:.1f}s)",
                flush=True,
            )
            (run_dir / "history.json").write_text(json.dumps(history, indent=2))
            ep_num = epoch + 1
            diag_entry = None
            if ep_num in (1, 2) or ep_num % 5 == 0 or ep_num == epochs:
                try:
                    diag_path = run_dir / "diag_history.json"
                    diag_hist = json.loads(diag_path.read_text()) if diag_path.is_file() else []
                    xb_p = torch.stack([val_ds[k][0] for k in range(min(32, len(val_ds)))], dim=0)
                    xb_p = xb_p.to(device, non_blocking=True).to(torch.float32).div_(255.0).sub_(mean_t).div_(std_t)
                    diag_entry = collect_layer_diagnostics(raw_model, xb_p, ep_num)
                    diag_hist.append(diag_entry)
                    diag_path.write_text(json.dumps(diag_hist, indent=2))
                except Exception as diag_exc:
                    print(f"[diag] ep={ep_num} skipped: {diag_exc!r}", flush=True)
            log_wandb_metrics(wb_run, row, diag_entry)
            atomic_save(
                {
                    "epoch": epoch + 1,
                    "epochs": epochs,
                    "global_batch_size": batch_size,
                    "lr": lr,
                    "arm": arm,
                    "seed": seed,
                    "model": raw_model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "history": history,
                },
                rec_path,
            )

            # Wall-time safety stop (leave margin for next epoch)
            elapsed = time.monotonic() - t_job0
            if (epoch + 1) < epochs and (elapsed + ep_sec * 1.35 + 120.0) > max_wall_sec:
                print(f"[in1k] Wall-time safety stop for {arm}-s{seed} at epoch {epoch+1}/{epochs}", flush=True)
                return

        # Freeze final weights cleanly and remove recovery state
        final_path = run_dir / "final.pt"
        atomic_save({"arm": arm, "seed": seed, "spec": raw_model.spec, "model": raw_model.state_dict()}, final_path)
        rec_path.unlink(missing_ok=True)
        comp = {
            "arm": arm,
            "seed": seed,
            "epochs": epochs,
            "total_params": n_params,
            "block_params": stats["block_params"],
            "block_gflops": stats["block_gflops"],
            "final_val_ce": history[-1]["val_ce"],
            "final_val_top1": history[-1]["val_top1"],
            "final_val_top5": history[-1]["val_top5"],
            "median_epoch_sec": float(np.median([h["sec"] for h in history])),
            "final_ckpt_sha256": sha256_file(final_path),
            "spec": raw_model.spec,
        }
        complete_path.write_text(json.dumps(comp, indent=2))
        print(f"[in1k] COMPLETED {arm}-s{seed}: val_top1={comp['final_val_top1']:.2f}% val_ce={comp['final_val_ce']:.4f}", flush=True)
    finally:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        lock_fp.close()


@torch.inference_mode()
def benchmark_and_locked_test(arms: List[str], seed: int, data_dir: Path, run_root: Path, out_json: Path) -> None:
    """Run ONCE after all compared arms freeze: official 50k test + back-to-back single-GPU timing."""
    if out_json.exists():
        print(f"[barrier] Already written: {out_json}", flush=True)
        return
    for arm in arms:
        if not (run_root / f"{arm}-s{seed}" / "complete.json").exists():
            print(f"[barrier] Waiting: {arm}-s{seed} not complete yet.", flush=True)
            return

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    val_npz = np.load(data_dir / "val_index.npz")
    val_starts, val_lengths = load_index_starts_lengths(val_npz)
    test_indices = np.arange(len(val_npz["labels"]), dtype=np.int64)
    val_cpu_tf = v2.Compose([
        v2.Resize(256, interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
        v2.CenterCrop(224),
    ])
    test_ds = FlatBinaryImageNet(
        data_dir / "val.bin", val_starts, val_lengths, val_npz["labels"], test_indices, val_cpu_tf
    )
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)

    results = {"gpu": torch.cuda.get_device_name(0), "arms": {}}
    dummy = torch.randn(128, 3, 224, 224, device=device, dtype=torch.bfloat16)

    for arm in arms:
        run_dir = run_root / f"{arm}-s{seed}"
        comp = json.loads((run_dir / "complete.json").read_text())
        ckpt_path = run_dir / "final.pt"
        assert sha256_file(ckpt_path) == comp["final_ckpt_sha256"], f"SHA mismatch for {arm}"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = DeiTSmall(arm=arm, drop_path_rate=0.0).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        # Official 50,000-image locked test evaluation
        test_m = evaluate(model, test_loader, mean_t, std_t, device)

        # Single-GPU latency benchmark (batch 128, bf16, eager and compiled)
        def time_fn(fn):
            for _ in range(15):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _ = fn(dummy)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            for _ in range(60):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _ = fn(dummy)
            t1.record()
            torch.cuda.synchronize()
            return t0.elapsed_time(t1) / 60.0, torch.cuda.max_memory_allocated() / (1024 ** 2)

        eager_ms, eager_mib = time_fn(model)
        comp_model = torch.compile(model)
        comp_ms, comp_mib = time_fn(comp_model)

        results["arms"][arm] = {
            **comp,
            "test_ce": round(test_m["ce"], 5),
            "test_top1": round(test_m["top1"], 3),
            "test_top5": round(test_m["top5"], 3),
            "eager_ms_b128": round(eager_ms, 3),
            "compiled_ms_b128": round(comp_ms, 3),
            "compiled_peak_mib": round(comp_mib, 1),
        }
        print(
            f"[locked-test] {arm:14s} | test_top1={test_m['top1']:.2f}% test_ce={test_m['ce']:.4f} | "
            f"compiled={comp_ms:.2f}ms/128 eager={eager_ms:.2f}ms/128",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[barrier] Wrote locked test + benchmark to {out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", type=Path, default=Path("/work/nvme/bjue/lfernandezsarmiento/imagenet_fast"))
    p.add_argument("--run-root", type=Path, default=Path("/projects/bjue/lfernandezsarmiento/imagenet1k-deits-20261127/runs"))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--max-wall-sec", type=float, default=6600.0)
    p.add_argument("--barrier-arms", type=str, default="uniform,gamma_cap,skip25")
    args = p.parse_args()

    if args.arm == "barrier":
        arms = [a.strip() for a in args.barrier_arms.split(",") if a.strip()]
        benchmark_and_locked_test(arms, args.seed, args.data_dir, args.run_root, args.run_root.parent / "results" / "locked_test_and_benchmark.json")
    else:
        train_arm(
            arm=args.arm,
            seed=args.seed,
            data_dir=args.data_dir,
            run_root=args.run_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            num_workers=args.num_workers,
            use_compile=not args.no_compile,
            max_wall_sec=args.max_wall_sec,
        )
        done_file = args.run_root / f"{args.arm}-s{args.seed}" / "complete.json"
        barrier_pending = args.arm in ("uniform", "gamma_cap", "skip25") and not (args.run_root.parent / "results" / "locked_test_and_benchmark.json").is_file()
        if not barrier_pending:
            # Spill over whenever primary arm finished OR skipped (already complete / locked by sibling)
            _invoke_gpu_spillover(f"in1k_{args.arm}")


def _invoke_gpu_spillover(caller: str) -> None:
    try:
        import importlib.util
        sp = "/projects/bjue/lfernandezsarmiento/gpu_spillover_dispatcher.py"
        if Path(sp).is_file():
            spec = importlib.util.spec_from_file_location("gpu_spillover_dispatcher", sp)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.maybe_run_spillover(caller)
    except Exception as _exc:
        print(f"[spillover-hook] ({caller}) skipped: {_exc!r}", flush=True)


if __name__ == "__main__":
    main()
