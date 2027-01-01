"""2-GPU DistributedDataParallel (DDP) ImageNet-1K DeiT-S trainer (exact 512 global batch).

Reuses the exact dataset, augmentations, optimizer, LR schedule, and checkpoint schema of
`train.py` with `batch_size // world_size` per rank (= 256/GPU on 2 GPUs -> exact 512 global
batch size and identical 2,404 updates/epoch). Supports atomic per-epoch recovery, cooperative
Lustre `flock` locking across Delta and DeltaAI, and automatic locked 50K test barrier once
both `uniform-s1` and `gamma_cap-s1` freeze.
"""
from __future__ import annotations

import os
os.environ["CXX"] = "g++"
os.environ["CC"] = "gcc"

import argparse
import datetime
import fcntl
import json
import platform
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.transforms import v2

from models import DeiTSmall, count_block_flops_and_params
from gate_hessian_in1k import HESSIAN_ARMS, HESSIAN_EPOCHS, record_in1k_gate_hessian
from train import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FlatBinaryImageNet,
    atomic_save,
    benchmark_and_locked_test,
    build_optimizer,
    cosine_lr,
    load_index_starts_lengths,
    maybe_stage_to_local_nvme,
    random_erasing_per_image,
    sha256_file,
)


@torch.inference_mode()
def evaluate_ddp(
    model: torch.nn.Module,
    loader: DataLoader,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    stats = torch.zeros(4, device=device, dtype=torch.float64)
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(torch.float32).div_(255.0).sub_(mean_t).div_(std_t)
        y = y.to(device, non_blocking=True, dtype=torch.long)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x).float()
        stats[0] += F.cross_entropy(logits, y, reduction="sum").item()
        _, top5 = logits.topk(5, dim=1)
        stats[1] += (top5[:, 0] == y).sum().item()
        stats[2] += (top5 == y.unsqueeze(1)).any(dim=1).sum().item()
        stats[3] += y.size(0)
    if dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    total = max(1.0, float(stats[3].item()))
    return {
        "ce": float(stats[0].item()) / total,
        "top1": 100.0 * float(stats[1].item()) / total,
        "top5": 100.0 * float(stats[2].item()) / total,
        "n": int(round(total)),
    }


def _invoke_gpu_spillover(caller: str) -> None:
    try:
        import importlib.util
        sp = "/projects/bjue/lfernandezsarmiento/gpu_spillover_dispatcher.py"
        if Path(sp).is_file():
            spec = importlib.util.spec_from_file_location("gpu_spillover_dispatcher", sp)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.maybe_run_spillover(caller)
    except Exception as exc:
        print(f"[spillover-hook] ({caller}) skipped: {exc!r}", flush=True)


# Priority-ordered 2-GPU DDP targets for cooperative pool / aged Slurm workers.
# Override via env var COLLAB_TARGETS="arm:seed:epochs,..." if running a subset.
AGED_REROUTE_TARGETS = [
    # Priority 1: L=36 core 7-schedule set (s0)
    ("d36_uniform", 0, 100),
    ("d36_unit_uniform", 0, 100),
    ("d36_gamma_cap", 0, 100),
    ("d36_gamma_cap_rev", 0, 100),
    ("d36_skip375_iso160", 0, 160),
    ("d36_skip375_rev", 0, 100),
    # Priority 2: L=24 s0 holes (15-block x+f(x) equal-compute shallow control + reversed removal + LayerScale)
    ("d24_unit_depth15_iso160", 0, 160),
    ("d24_skip375_rev", 0, 100),
    ("d24_layerscale", 0, 100),
    # Priority 3: L=12 equal-compute 9-block x+f(x) shallow control
    ("unit_depth9_iso133", 0, 133),
    # Priority 4: L=24 n=3 seeds (unit_uniform, uniform, gamma_cap, gamma_cap_rev, skip375_iso160)
    ("d24_unit_uniform", 1, 100),
    ("d24_uniform", 1, 100),
    ("d24_gamma_cap", 1, 100),
    ("d24_gamma_cap_rev", 1, 100),
    ("d24_skip375_iso160", 1, 160),
    ("d24_unit_uniform", 2, 100),
    ("d24_uniform", 2, 100),
    ("d24_gamma_cap", 2, 100),
    ("d24_gamma_cap_rev", 2, 100),
    ("d24_skip375_iso160", 2, 160),
    # Priority 5: L=12 remaining n=3 seeds
    ("skip25_iso133", 2, 133),
    ("skip25", 2, 100),
    ("skip25_rev", 1, 100),
    ("skip25_rev", 2, 100),
    ("gamma_cap_rev", 1, 100),
    ("gamma_cap_rev", 2, 100),
]


def _get_reroute_targets():
    raw = os.environ.get("COLLAB_TARGETS", "").strip()
    if not raw:
        return AGED_REROUTE_TARGETS
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        arm, seed, epochs = item.split(":")
        out.append((arm.strip(), int(seed), int(epochs)))
    return out


def _is_lock_free(lock_path: Path) -> bool:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fp = open(lock_path, "w")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        return True
    except BlockingIOError:
        return False
    finally:
        fp.close()


def _is_claimed_remotely_on_wandb(arm: str, seed: int, run_root: Path, target_epochs: int = 100) -> bool:
    """Return True if another account/machine already started or finished this run on W&B.

    If a local recovery.pt already exists in run_root, we own this run locally and
    must resume it (return False). Otherwise, check W&B for deterministic run_id
    `in1k_{arm}_s{seed}` so two independent accounts never duplicate each other's work.
    Crashed/failed remote runs that did not complete `target_epochs` are treated as
    unclaimed so transient ep-0 crashes never permanently orphan a target.
    """
    if (run_root / f"{arm}-s{seed}" / "recovery.pt").is_file():
        return False
    if os.environ.get("WANDB_MODE", "").lower() == "disabled":
        return False
    if os.environ.get("DISABLE_WANDB_CLAIM_CHECK", "0") == "1":
        return False
    try:
        import wandb

        entity = os.environ.get("WANDB_ENTITY", "llama2cmu")
        project = os.environ.get("WANDB_PROJECT", "imagenet1k-deits-residual-gates")
        run_id = f"in1k_{arm}_s{seed}"
        api = wandb.Api(timeout=10)
        run = api.run(f"{entity}/{project}/{run_id}")
        state = str(getattr(run, "state", "unknown")).lower()
        logged_ep = int(run.summary.get("epoch", 0) or 0) if getattr(run, "summary", None) else 0
        if state in ("failed", "crashed", "killed") and logged_ep < target_epochs:
            print(
                f"[wandb-claim] Allowing retry for {arm}-s{seed}: remote W&B run is {state} at ep {logged_ep}/{target_epochs}",
                flush=True,
            )
            return False
        print(
            f"[wandb-claim] Skipping {arm}-s{seed}: already claimed on W&B ({entity}/{project}/{run_id}, state={state}, ep={logged_ep})",
            flush=True,
        )
        return True
    except Exception:
        # Run does not exist (404) or W&B unreachable -> treat as unclaimed.
        return False


def _select_aged_reroute_target(run_root: Path):
    """Return (target_tuple_or_None, all_targets_complete)."""
    all_done = True
    for t_arm, t_seed, t_epochs in _get_reroute_targets():
        if (run_root / f"{t_arm}-s{t_seed}" / "complete.json").is_file():
            continue
        if _is_claimed_remotely_on_wandb(t_arm, t_seed, run_root, target_epochs=t_epochs):
            continue
        all_done = False
        if _is_lock_free(run_root / "locks" / f"{t_arm}-s{t_seed}.lock"):
            return (t_arm, t_seed, t_epochs), False
    return None, all_done


def _invoke_per_rank_spillover(local_rank: int, caller: str) -> None:
    cvd = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    if cvd and local_rank < len(cvd):
        os.environ["CUDA_VISIBLE_DEVICES"] = cvd[local_rank]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)
    _invoke_gpu_spillover(caller)


def train_arm_ddp(
    arm: str,
    seed: int,
    data_dir: Path,
    run_root: Path,
    epochs: int,
    global_batch_size: int,
    lr: float,
    weight_decay: float,
    num_workers: int,
    use_compile: bool,
    max_wall_sec: float,
    barrier_arms: List[str],
    manage_dist: bool = True,
    run_spillover: bool = True,
) -> None:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = (rank == 0)

    if manage_dist and world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method="env://", timeout=datetime.timedelta(minutes=45))

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    assert global_batch_size % world_size == 0, f"global_batch_size={global_batch_size} not divisible by world_size={world_size}"
    local_bs = global_batch_size // world_size

    run_dir = run_root / f"{arm}-s{seed}"
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_root / "locks").mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    complete_path = run_dir / "complete.json"
    if complete_path.exists():
        if is_main:
            print(f"[in1k-ddp] {arm}-s{seed} already complete.", flush=True)
        if manage_dist and world_size > 1:
            dist.destroy_process_group()
        return

    # Rank 0 acquires non-blocking Lustre flock and broadcasts acquisition status
    wb_run = None
    lock_fp = None
    acquired = torch.tensor([1], device=device, dtype=torch.int64)
    if is_main:
        lock_fp = open(run_root / "locks" / f"{arm}-s{seed}.lock", "w")
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[in1k-ddp] {arm}-s{seed} locked by another worker; skipping.", flush=True)
            lock_fp.close()
            lock_fp = None
            acquired[0] = 0
    if world_size > 1:
        dist.broadcast(acquired, src=0)
    if int(acquired.item()) == 0:
        if manage_dist and world_size > 1:
            dist.destroy_process_group()
        return

    try:
        t_job0 = time.monotonic()
        # Rank 0 stages NVMe first, then barrier so rank 1 reuses warm NVMe cleanly
        staged_str = str(data_dir)
        if is_main:
            staged_str = str(maybe_stage_to_local_nvme(data_dir, max_wall_sec))
        if world_size > 1:
            obj_list = [staged_str]
            dist.broadcast_object_list(obj_list, src=0)
            staged_str = obj_list[0]
        data_dir = Path(staged_str)

        if hasattr(os, "sched_getaffinity"):
            per_rank_cpus = max(1, len(os.sched_getaffinity(0)) // max(1, world_size))
            if platform.machine() == "x86_64":
                num_workers = max(num_workers, min(14, max(4, per_rank_cpus - 1)))
            else:
                # Grace ARM (72 cores/GH200): saturate JPEG decode + crop with up to 44 workers/rank
                num_workers = max(num_workers, min(44, max(8, per_rank_cpus - 4)))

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
        assert len(val_indices) % world_size == 0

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
        if is_main:
            print(
                f"[in1k-ddp] world={world_size} local_bs={local_bs} global_bs={global_batch_size} workers/rank={num_workers} | "
                f"Arm={arm} seed={seed} | total_params={n_params/1e6:.3f}M | block_gflops={stats['block_gflops']:.3f}",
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
                if is_main:
                    print(
                        f"[schedule-guard] Locking epochs={int(ckpt['epochs'])} from checkpoint "
                        f"(overriding CLI --epochs={epochs}) for {arm}-s{seed}",
                        flush=True,
                    )
                epochs = int(ckpt["epochs"])
            if "lr" in ckpt and abs(float(ckpt["lr"]) - lr) > 1e-9:
                if is_main:
                    print(
                        f"[schedule-guard] Locking lr={float(ckpt['lr']):.2e} from checkpoint "
                        f"(overriding CLI --lr={lr:.2e}) for {arm}-s{seed}",
                        flush=True,
                    )
                lr = float(ckpt["lr"])
            if "global_batch_size" in ckpt and int(ckpt["global_batch_size"]) != global_batch_size:
                raise ValueError(
                    f"[schedule-guard] Global batch size mismatch on resume for {arm}-s{seed}: "
                    f"ckpt={ckpt['global_batch_size']} vs CLI={global_batch_size}"
                )
            if start_epoch >= 6 and history and "lr" in history[-1]:
                prev_lr = float(history[-1]["lr"])
                next_lr = cosine_lr(start_epoch, epochs, peak_lr=lr, warmup_epochs=5, min_lr=1e-5)
                if prev_lr > 0 and abs(next_lr - prev_lr) / prev_lr > 0.15:
                    raise ValueError(
                        f"[schedule-guard] Cosine LR discontinuity on resume for {arm}-s{seed} "
                        f"at ep {start_epoch}: prev_lr={prev_lr:.2e} -> next_lr={next_lr:.2e} (epochs={epochs})"
                    )
            if is_main:
                print(f"[in1k-ddp] Resumed {arm}-s{seed} from epoch {start_epoch}/{epochs}", flush=True)

        if use_compile and device.type == "cuda":
            # Avoid PyTorch 2.12.1 DDPOptimizer submod-split crash on scalar float gates (L>=36):
            # AttributeError: 'float' object has no attribute 'meta' in aot_autograd pre_compile.
            torch._dynamo.config.optimize_ddp = False
        ddp_model = (
            DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None)
            if world_size > 1
            else raw_model
        )
        model = torch.compile(ddp_model) if (use_compile and device.type == "cuda") else ddp_model
        from models import collect_layer_diagnostics, init_wandb_run, log_wandb_metrics
        wb_run = (
            init_wandb_run(
                project="imagenet1k-deits-residual-gates",
                run_id=f"in1k_{arm}_s{seed}",
                name=f"{arm}-s{seed}",
                config={"arm": arm, "seed": seed, "epochs": epochs, "global_batch_size": global_batch_size, "lr": lr, "weight_decay": weight_decay, "block_gflops": stats["block_gflops"], "total_params": n_params, "world_size": world_size},
            )
            if is_main
            else None
        )

        train_sampler = DistributedSampler(
            train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed * 10000, drop_last=True
        )
        val_sampler = DistributedSampler(
            val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=local_bs,
            sampler=train_sampler,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=num_workers > 0,
            prefetch_factor=4 if num_workers > 0 else None,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=local_bs,
            sampler=val_sampler,
            shuffle=False,
            num_workers=max(2, num_workers // 2) if num_workers > 0 else 0,
            pin_memory=(device.type == "cuda"),
            persistent_workers=num_workers > 0,
            prefetch_factor=2 if num_workers > 0 else None,
        )

        mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        mix_fn = v2.RandomChoice([
            v2.MixUp(alpha=0.8, num_classes=1000),
            v2.CutMix(alpha=1.0, num_classes=1000),
        ])

        if start_epoch == 0 and arm in HESSIAN_ARMS:
            if is_main:
                try:
                    h_m = record_in1k_gate_hessian(
                        raw_model, val_ds, mean_t, std_t, run_dir, arm, seed, epoch=0
                    )
                    if wb_run is not None and isinstance(h_m, dict):
                        try:
                            wb_run.log(
                                {
                                    "epoch": 0,
                                    **{f"hessian/{k}": v for k, v in h_m.items() if isinstance(v, (int, float))},
                                },
                                step=0,
                            )
                        except Exception:
                            pass
                except Exception as h_exc:
                    print(f"[hessian] ep=0 skipped: {h_exc!r}", flush=True)
            if world_size > 1:
                dist.barrier()

        for epoch in range(start_epoch, epochs):
            ep_t0 = time.monotonic()
            train_sampler.set_epoch(epoch)
            # Distinct per-rank aug/mix seed so each rank augments independently
            ep_seed = seed * 10000 + epoch * 17 + rank
            torch.manual_seed(ep_seed)
            np.random.seed(ep_seed)
            random.seed(ep_seed)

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

            if world_size > 1:
                dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
                train_obj = float(loss_sum.item()) / max(1, n_steps * world_size)
            else:
                train_obj = float(loss_sum.item()) / max(1, n_steps)

            val_m = evaluate_ddp(model, val_loader, mean_t, std_t, device)
            ep_sec = time.monotonic() - ep_t0

            stop_flag = torch.tensor([0], device=device, dtype=torch.int64)
            if is_main:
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
                    f"[ep-ddp] {arm} s{seed} {epoch+1:3d}/{epochs} | val_ce={row['val_ce']:.4f} "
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
                h_metrics = None
                if arm in HESSIAN_ARMS and (ep_num in HESSIAN_EPOCHS or ep_num == epochs):
                    try:
                        h_metrics = record_in1k_gate_hessian(
                            raw_model, val_ds, mean_t, std_t, run_dir, arm, seed, epoch=ep_num
                        )
                    except Exception as h_exc:
                        print(f"[hessian] ep={ep_num} skipped: {h_exc!r}", flush=True)
                log_wandb_metrics(wb_run, row, diag_entry)
                if wb_run is not None and isinstance(h_metrics, dict):
                    try:
                        wb_run.log(
                            {
                                "epoch": ep_num,
                                **{f"hessian/{k}": v for k, v in h_metrics.items() if isinstance(v, (int, float))},
                            },
                            step=ep_num,
                        )
                    except Exception:
                        pass
                atomic_save(
                    {
                        "epoch": epoch + 1,
                        "epochs": epochs,
                        "global_batch_size": global_batch_size,
                        "lr": lr,
                        "arm": arm,
                        "seed": seed,
                        "model": raw_model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "history": history,
                    },
                    rec_path,
                )
                elapsed = time.monotonic() - t_job0
                if (epoch + 1) < epochs and (elapsed + ep_sec * 1.40 + 120.0) > max_wall_sec:
                    print(f"[in1k-ddp] Wall-time safety stop for {arm}-s{seed} at epoch {epoch+1}/{epochs}", flush=True)
                    stop_flag[0] = 1
            if world_size > 1:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                return

        if is_main:
            final_path = run_dir / "final.pt"
            atomic_save({"arm": arm, "seed": seed, "spec": raw_model.spec, "model": raw_model.state_dict()}, final_path)
            rec_path.unlink(missing_ok=True)
            comp = {
                "arm": arm,
                "seed": seed,
                "epochs": epochs,
                "world_size": world_size,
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
            (run_dir / "complete.json").write_text(json.dumps(comp, indent=2))
            print(
                f"[in1k-ddp] COMPLETED {arm}-s{seed}: val_top1={comp['final_val_top1']:.2f}% val_ce={comp['final_val_ce']:.4f}",
                flush=True,
            )

            # If all paired seed-1 barrier arms are now complete, run locked 50K test once!
            out_barrier = run_root.parent / "results" / f"locked_test_seed{seed}.json"
            if barrier_arms and not out_barrier.exists():
                if all((run_root / f"{a}-s{seed}" / "complete.json").exists() for a in barrier_arms):
                    bf = open(run_root / "locks" / f"barrier_s{seed}.lock", "w")
                    try:
                        fcntl.flock(bf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        benchmark_and_locked_test(barrier_arms, seed, data_dir, run_root, out_barrier)
                    except BlockingIOError:
                        print(f"[in1k-ddp] Seed-{seed} barrier locked by sibling worker.", flush=True)
                    finally:
                        try:
                            fcntl.flock(bf.fileno(), fcntl.LOCK_UN)
                        finally:
                            bf.close()

            if run_spillover:
                _invoke_gpu_spillover(f"in1k_ddp_{arm}_s{seed}")

        if world_size > 1:
            dist.barrier()
    finally:
        if wb_run is not None:
            try:
                wb_run.finish()
            except Exception:
                pass
        if lock_fp is not None:
            try:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fp.close()
        if manage_dist and world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


def _run_aged_reroute_loop(args: argparse.Namespace) -> None:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = (rank == 0)
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    orig_dir = args.run_root / f"{args.arm}-s{args.seed}"
    orig_bak = orig_dir / "complete.json.bak"
    orig_comp = orig_dir / "complete.json"

    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method="env://", timeout=datetime.timedelta(minutes=45))

    t_alloc0 = time.monotonic()
    try:
        for _ in range(len(AGED_REROUTE_TARGETS) + 2):
            rem_wall = args.max_wall_sec - (time.monotonic() - t_alloc0)
            if rem_wall < 600.0:
                if is_main:
                    print(
                        f"[aged-reroute] job={job_id} ({args.arm}-s{args.seed}) remaining wall "
                        f"{rem_wall:.0f}s < 600s; exiting for clean requeue.",
                        flush=True,
                    )
                break

            payload = [None, False]
            if is_main:
                target, all_done = _select_aged_reroute_target(args.run_root)
                payload = [target, all_done]
            if world_size > 1:
                dist.broadcast_object_list(payload, src=0)
            target, all_done = payload[0], bool(payload[1])

            if all_done:
                if is_main:
                    if orig_bak.is_file() and not orig_comp.is_file():
                        orig_bak.rename(orig_comp)
                    print(
                        f"[aged-reroute] job={job_id} ({args.arm}-s{args.seed}): all 2-GPU reroute targets complete; "
                        f"restored complete.json and handing off to per-GPU spillover.",
                        flush=True,
                    )
                break

            if target is None:
                if is_main:
                    print(
                        f"[aged-reroute] job={job_id} ({args.arm}-s{args.seed}): all remaining 2-GPU targets currently locked "
                        f"by sibling jobs; handing off BOTH GPUs to single-GPU spillover.",
                        flush=True,
                    )
                break

            t_arm, t_seed, t_epochs = target
            if is_main:
                print(
                    f"[aged-reroute] job={job_id} ({args.arm}-s{args.seed}, priority-preserved) -> "
                    f"{t_arm}-s{t_seed} (epochs={t_epochs}, rem_wall={rem_wall:.0f}s)",
                    flush=True,
                )
            train_arm_ddp(
                arm=t_arm,
                seed=t_seed,
                data_dir=args.data_dir,
                run_root=args.run_root,
                epochs=t_epochs,
                global_batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                num_workers=args.num_workers,
                use_compile=not args.no_compile,
                max_wall_sec=rem_wall,
                barrier_arms=[],
                manage_dist=False,
                run_spillover=False,
            )
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()

    rem_wall = args.max_wall_sec - (time.monotonic() - t_alloc0)
    if rem_wall >= 300.0:
        _invoke_per_rank_spillover(local_rank, f"aged_reroute_{args.arm}_s{args.seed}_gpu{local_rank}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", type=str, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data-dir", type=Path, default=Path("/work/nvme/bjue/lfernandezsarmiento/imagenet_fast"))
    p.add_argument("--run-root", type=Path, default=Path("/projects/bjue/lfernandezsarmiento/imagenet1k-deits-20261127/runs"))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--max-wall-sec", type=float, default=19200.0)
    p.add_argument("--barrier-arms", type=str, default="uniform,gamma_cap")
    args = p.parse_args()

    orig_dir = args.run_root / f"{args.arm}-s{args.seed}"
    if (orig_dir / "complete.json.bak").is_file() and not (orig_dir / "complete.json").is_file():
        _run_aged_reroute_loop(args)
        return

    barms = [a.strip() for a in args.barrier_arms.split(",") if a.strip()]
    train_arm_ddp(
        arm=args.arm,
        seed=args.seed,
        data_dir=args.data_dir,
        run_root=args.run_root,
        epochs=args.epochs,
        global_batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        use_compile=not args.no_compile,
        max_wall_sec=args.max_wall_sec,
        barrier_arms=barms,
    )


if __name__ == "__main__":
    main()
