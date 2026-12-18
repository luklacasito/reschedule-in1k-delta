"""Exact 2L x 2L Gate-Hessian measurement for ImageNet-1K DeiT-S (L=12 or L=24).

Uses pure IEEE float32 double-backward with SDPBackend.MATH, matching the exact
protocol of `gate_hessian_20261201` (CIFAR-100) and `tiny_imagenet_gate_hessian_20261207`
(Tiny ImageNet-200). Designed to run as a lightweight rank-0 hook inside `train_ddp.py`
at epochs (0, 1, 5, 10, 25, 75, 100) without touching any held-out test split.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HESSIAN_EPOCHS = (0, 1, 5, 10, 25, 75, 100)


def analyze_hessian(grad: np.ndarray, H: np.ndarray) -> dict[str, Any]:
    """Compute exact cross-branch coupling summary metrics matching CIFAR-100 / Tiny ImageNet."""
    L = H.shape[0] // 2
    # K[i, j] = -d^2 L / (dg_{M,i} dg_{A,j})  (positive = cooperative: raising both lowers loss)
    K = -H[L:, :L]
    d_a = np.maximum(np.abs(np.diag(H[:L, :L])), 1e-8)
    d_m = np.maximum(np.abs(np.diag(H[L:, L:])), 1e-8)
    K_norm = K / np.sqrt(np.outer(d_m, d_a))

    # M before A: MLP block i < Attention block j (lower triangle of K^T, upper triangle of K)
    iu_fwd = np.triu_indices(L, k=1)   # i < j => MLP i before Attn j
    il_rev = np.tril_indices(L, k=-1)  # i > j => Attn j before MLP i

    fwd_vals = K[iu_fwd]
    rev_vals = K[il_rev]
    mean_fwd = float(np.mean(fwd_vals))
    mean_rev = float(np.mean(rev_vals))
    delta_K = mean_fwd - mean_rev
    gamma_hat = float(mean_rev / mean_fwd) if abs(mean_fwd) > 1e-12 else float("nan")
    frac_pos = float(np.mean(fwd_vals > 0.0))

    q25, q50, q75 = np.percentile(fwd_vals, [25, 50, 75])
    flat_iqr = float((q75 - q25) / max(abs(q50), 1e-12))

    mean_fwd_norm = float(np.mean(K_norm[iu_fwd]))
    mean_rev_norm = float(np.mean(K_norm[il_rev]))
    return {
        "depth": L,
        "mean_K_M_before_A": round(mean_fwd, 6),
        "mean_K_A_before_M": round(mean_rev, 6),
        "delta_K": round(delta_K, 6),
        "gamma_hat": round(gamma_hat, 5) if np.isfinite(gamma_hat) else None,
        "frac_pos_M_before_A": round(frac_pos, 4),
        "flatness_iqr_ratio": round(flat_iqr, 4),
        "mean_Knorm_M_before_A": round(mean_fwd_norm, 6),
        "mean_Knorm_A_before_M": round(mean_rev_norm, 6),
        "grad_norm_a": round(float(np.linalg.norm(grad[:L])), 6),
        "grad_norm_m": round(float(np.linalg.norm(grad[L:])), 6),
    }


def forward_with_gates_in1k(raw_model: torch.nn.Module, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    L = len(raw_model.blocks)
    h = raw_model._embed_tokens(x)
    ga = g[:L]
    gm = g[L:]
    for i, blk in enumerate(raw_model.blocks):
        if blk.has_attn:
            h = h + ga[i] * blk.attn(blk.norm1(h))
        if blk.has_mlp:
            h = h + gm[i] * blk.mlp(blk.norm2(h))
    return raw_model.head(raw_model.norm(h[:, 0]))


def exact_gate_hessian_in1k(
    raw_model: torch.nn.Module,
    sub_x: torch.Tensor,
    sub_y: torch.Tensor,
    g0_val: float,
    chunk_size: int = 25,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute exact (val_loss, grad[2L], H[2L, 2L]) in pure IEEE float32 via double-backward."""
    was_training = raw_model.training
    raw_model.eval()
    device = next(raw_model.parameters()).device
    L = len(raw_model.blocks)
    n_total = len(sub_y)

    loss_sum = 0.0
    grad_sum = torch.zeros(2 * L, dtype=torch.float64, device=device)
    hess_sum = torch.zeros((2 * L, 2 * L), dtype=torch.float64, device=device)

    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with sdpa_kernel(SDPBackend.MATH):
            for start in range(0, n_total, chunk_size):
                xb = sub_x[start : start + chunk_size].to(device, non_blocking=True)
                yb = sub_y[start : start + chunk_size].to(device, non_blocking=True)

                g = torch.full((2 * L,), g0_val, dtype=torch.float32, device=device, requires_grad=True)
                logits = forward_with_gates_in1k(raw_model, xb, g)
                loss = F.cross_entropy(logits, yb, reduction="sum")
                grad = torch.autograd.grad(loss, g, create_graph=True)[0]

                loss_sum += float(loss.detach().item())
                grad_sum += grad.detach().to(torch.float64)

                for k in range(2 * L):
                    row_k = torch.autograd.grad(grad[k], g, retain_graph=(k < 2 * L - 1))[0]
                    hess_sum[k] += row_k.detach().to(torch.float64)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        if was_training:
            raw_model.train()

    mean_loss = loss_sum / n_total
    mean_grad = (grad_sum / n_total).cpu().numpy()
    mean_hess = (hess_sum / n_total).cpu().numpy()
    asym = float(np.max(np.abs(mean_hess - mean_hess.T)))
    rel_asym = asym / max(1.0, float(np.max(np.abs(mean_hess))))
    assert rel_asym < 1e-4, f"Hessian relative asymmetry too large: {rel_asym} (abs={asym})"
    mean_hess = 0.5 * (mean_hess + mean_hess.T)
    return mean_loss, mean_grad, mean_hess


def build_val_subset_in1k(
    val_ds: Any,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    n_samples: int = 500,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic evenly strided subset of internal validation set (stays on CPU until chunked)."""
    n_avail = len(val_ds)
    n_take = min(n_samples, n_avail)
    idxs = np.linspace(0, n_avail - 1, n_take, dtype=int).tolist()
    xs = torch.stack([val_ds[i][0] for i in idxs], dim=0).to(torch.float32).div_(255.0)
    ys = torch.tensor([int(val_ds[i][1]) for i in idxs], dtype=torch.long)
    m_cpu = mean_t.detach().cpu().to(torch.float32)
    s_cpu = std_t.detach().cpu().to(torch.float32)
    xs = xs.sub_(m_cpu).div_(s_cpu)
    return xs, ys


def record_in1k_gate_hessian(
    raw_model: torch.nn.Module,
    val_ds: Any,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    run_dir: Path,
    arm: str,
    seed: int,
    epoch: int,
    n_samples: int = 500,
    chunk_size: int = 25,
) -> dict[str, Any]:
    """Measure and incrementally persist exact 2L x 2L gate Hessian at `epoch`."""
    json_path = run_dir / f"hessian_{arm}_s{seed}.json"
    npz_path = run_dir / f"hessian_{arm}_s{seed}.npz"

    rec: dict[str, Any] = {}
    if json_path.is_file():
        try:
            rec = json.loads(json_path.read_text())
        except Exception:
            rec = {}
    ckpts = rec.get("checkpoints", {})
    if str(epoch) in ckpts and npz_path.is_file():
        return ckpts[str(epoch)]

    t0 = time.monotonic()
    g0_val = float(raw_model.spec["gates_a"][0])
    sub_x, sub_y = build_val_subset_in1k(val_ds, mean_t, std_t, n_samples=n_samples)
    h_loss, grad, H = exact_gate_hessian_in1k(raw_model, sub_x, sub_y, g0_val=g0_val, chunk_size=chunk_size)
    metrics = analyze_hessian(grad, H)
    metrics["epoch"] = int(epoch)
    metrics["val_ce_sub"] = round(float(h_loss), 5)
    metrics["n_samples"] = int(len(sub_y))
    metrics["hessian_s"] = round(time.monotonic() - t0, 1)

    npz_arrays: dict[str, np.ndarray] = {}
    if npz_path.is_file():
        with np.load(npz_path) as existing:
            for k in existing.files:
                npz_arrays[k] = existing[k]
    npz_arrays[f"grad_ep{epoch}"] = grad
    npz_arrays[f"H_ep{epoch}"] = H
    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, **npz_arrays)
    tmp_npz.replace(npz_path)

    ckpts[str(epoch)] = metrics
    out_rec = {
        "arm": arm,
        "seed": seed,
        "depth": len(raw_model.blocks),
        "g0": g0_val,
        "n_samples": int(len(sub_y)),
        "checkpoints": ckpts,
    }
    tmp_json = json_path.with_suffix(".tmp.json")
    tmp_json.write_text(json.dumps(out_rec, indent=2))
    tmp_json.replace(json_path)

    print(
        f"[hessian] {arm}-s{seed} ep={epoch:3d} | fwd={metrics['mean_K_M_before_A']:+.5f} "
        f"rev={metrics['mean_K_A_before_M']:+.5f} γ̂={metrics['gamma_hat']} "
        f"pos={100*metrics['frac_pos_M_before_A']:.1f}% ({metrics['hessian_s']}s)",
        flush=True,
    )
    return metrics
