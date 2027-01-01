"""Exact 2L x 2L Gate-Hessian measurement for ImageNet-1K DeiT-S / ViT-B (L=12, 24, 36, 64).

Uses pure IEEE float32 double-backward with SDPBackend.MATH, matching the exact
protocol of `gate_hessian_20261201` (CIFAR-100) and `tiny_imagenet_gate_hessian_20261207`
(Tiny ImageNet-200). Evaluates at the model's actual per-layer gate vector `(gates_a, gates_m)`
and cleanly skips physically removed sublayers (`has_attn=False` / `has_mlp=False`) for
`gamma_cap`, `gamma_cap_rev`, and `skip*` schedules.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HESSIAN_EPOCHS = (0, 1, 5, 10, 25, 75, 100)

HESSIAN_ARMS = (
    # Uniform & unit-uniform baselines (L <= 36; L=64 omitted to avoid FP32 double-backward OOM on 40GB A100)
    "uniform",
    "d24_uniform",
    "d36_uniform",
    "d24_unit_uniform",
    "d36_unit_uniform",
    "ep300_uniform",
    "vitb_uniform",
    # Cosine width+gate schedules (ordered & reversed)
    "gamma_cap",
    "d24_gamma_cap",
    "d36_gamma_cap",
    "ep300_gamma_cap",
    "vitb_gamma_cap",
    "d24_gamma_cap_rev",
    "d36_gamma_cap_rev",
    # Sublayer-skip schedules (ordered, varwidth, & reversed)
    "skip25_iso133",
    "skip25_varwidth_iso133",
    "d24_skip375_iso160",
    "d24_skip375_varwidth",
    "d24_skip375_varwidth_iso160",
    "d36_skip375_iso160",
    "d36_skip375_varwidth_iso160",
    "ep300_skip25_iso400",
    "ep300_skip25_varwidth_iso400",
    "vitb_skip25_iso133",
    "vitb_skip25_varwidth_iso133",
    "d24_skip375_rev",
    "d36_skip375_rev",
)


def _zero_param_order_diagnostics(K: np.ndarray, both_active: np.ndarray) -> dict[str, Any]:
    """Compute Figure 5 zero-parameter diagnostics on depths with both active MLP and Attention."""
    idx = np.flatnonzero(both_active)
    m = len(idx)
    if m < 2:
        return {
            "n_both_active_blocks": int(m),
            "n_paired": 0,
            "paired_order_frac": None,
            "n_triads": 0,
            "triad_pos_frac": None,
            "triad_mean": None,
            "n_minors": 0,
            "minor_pos_frac": None,
            "minor_mean": None,
        }

    Ks = K[np.ix_(idx, idx)]
    iu = np.triu_indices(m, k=1)
    # Pairwise order: K[i, j] (MLP i before Attn j) vs K[j, i] (Attn i before MLP j)
    diff = Ks[iu] - Ks.T[iu]
    paired_frac = float(np.mean(diff > 0.0))

    # Ordered triad C_{ijk} = Delta_{ij} + Delta_{jk} - Delta_{ik} for i < j < k
    Delta = Ks - Ks.T
    triad_pos_frac = None
    triad_mean = None
    n_triads = 0
    if m >= 3:
        triads = []
        for i in range(m - 2):
            for j in range(i + 1, m - 1):
                # Vectorized over k = j+1 .. m-1
                c_vals = Delta[i, j] + Delta[j, j + 1 :] - Delta[i, j + 1 :]
                triads.append(c_vals)
        c_all = np.concatenate(triads)
        n_triads = int(c_all.size)
        triad_pos_frac = round(float(np.mean(c_all > 0.0)), 4)
        triad_mean = round(float(np.mean(c_all)), 6)

    # Scale-invariant 4-depth minor T_{ijkl} = K_{ij} K_{kl} - K_{il} K_{kj} for i < j < k < l
    minor_pos_frac = None
    minor_mean = None
    n_minors = 0
    if m >= 4:
        pos_cnt = 0
        sum_val = 0.0
        for i in range(m - 3):
            for j in range(i + 1, m - 2):
                k_ij = Ks[i, j]
                for k in range(j + 1, m - 1):
                    # Vectorized over l = k+1 .. m-1
                    t_vals = k_ij * Ks[k, k + 1 :] - Ks[i, k + 1 :] * Ks[k, j]
                    pos_cnt += int(np.sum(t_vals > 0.0))
                    sum_val += float(np.sum(t_vals))
                    n_minors += int(t_vals.size)
        if n_minors > 0:
            minor_pos_frac = round(pos_cnt / n_minors, 4)
            minor_mean = round(sum_val / n_minors, 8)

    return {
        "n_both_active_blocks": int(m),
        "n_paired": int(diff.size),
        "paired_order_frac": round(paired_frac, 4),
        "n_triads": n_triads,
        "triad_pos_frac": triad_pos_frac,
        "triad_mean": triad_mean,
        "n_minors": n_minors,
        "minor_pos_frac": minor_pos_frac,
        "minor_mean": minor_mean,
    }


def analyze_hessian(
    grad: np.ndarray,
    H: np.ndarray,
    active_a: Sequence[bool] | None = None,
    active_m: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute exact cross-branch coupling summary metrics over active (non-skipped) sublayers."""
    L = H.shape[0] // 2
    act_a = np.ones(L, dtype=bool) if active_a is None else np.asarray(active_a, dtype=bool)
    act_m = np.ones(L, dtype=bool) if active_m is None else np.asarray(active_m, dtype=bool)

    # K[i, j] = -d^2 L / (dg_{M,i} dg_{A,j})  (positive = cooperative: raising both lowers loss)
    K = -H[L:, :L]
    d_a = np.maximum(np.abs(np.diag(H[:L, :L])), 1e-8)
    d_m = np.maximum(np.abs(np.diag(H[L:, L:])), 1e-8)
    K_norm = K / np.sqrt(np.outer(d_m, d_a))

    active_pair_mask = np.outer(act_m, act_a)
    upper_mask = np.triu(np.ones((L, L), dtype=bool), k=1) & active_pair_mask  # i < j => MLP i before Attn j
    lower_mask = np.tril(np.ones((L, L), dtype=bool), k=-1) & active_pair_mask  # i > j => Attn j before MLP i

    fwd_vals = K[upper_mask]
    rev_vals = K[lower_mask]
    mean_fwd = float(np.mean(fwd_vals)) if fwd_vals.size > 0 else float("nan")
    mean_rev = float(np.mean(rev_vals)) if rev_vals.size > 0 else float("nan")
    delta_K = mean_fwd - mean_rev if (np.isfinite(mean_fwd) and np.isfinite(mean_rev)) else float("nan")
    gamma_hat = float(mean_rev / mean_fwd) if (np.isfinite(mean_fwd) and np.isfinite(mean_rev) and abs(mean_fwd) > 1e-12) else float("nan")
    frac_pos = float(np.mean(fwd_vals > 0.0)) if fwd_vals.size > 0 else float("nan")

    if fwd_vals.size > 0:
        q25, q50, q75 = np.percentile(fwd_vals, [25, 50, 75])
        flat_iqr = float((q75 - q25) / max(abs(q50), 1e-12))
    else:
        flat_iqr = float("nan")

    mean_fwd_norm = float(np.mean(K_norm[upper_mask])) if fwd_vals.size > 0 else float("nan")
    mean_rev_norm = float(np.mean(K_norm[lower_mask])) if rev_vals.size > 0 else float("nan")

    out: dict[str, Any] = {
        "depth": L,
        "n_active_a": int(act_a.sum()),
        "n_active_m": int(act_m.sum()),
        "n_fwd_pairs": int(fwd_vals.size),
        "n_rev_pairs": int(rev_vals.size),
        "mean_K_M_before_A": round(mean_fwd, 6) if np.isfinite(mean_fwd) else None,
        "mean_K_A_before_M": round(mean_rev, 6) if np.isfinite(mean_rev) else None,
        "delta_K": round(delta_K, 6) if np.isfinite(delta_K) else None,
        "gamma_hat": round(gamma_hat, 5) if np.isfinite(gamma_hat) else None,
        "frac_pos_M_before_A": round(frac_pos, 4) if np.isfinite(frac_pos) else None,
        "flatness_iqr_ratio": round(flat_iqr, 4) if np.isfinite(flat_iqr) else None,
        "mean_Knorm_M_before_A": round(mean_fwd_norm, 6) if np.isfinite(mean_fwd_norm) else None,
        "mean_Knorm_A_before_M": round(mean_rev_norm, 6) if np.isfinite(mean_rev_norm) else None,
        "grad_norm_a": round(float(np.linalg.norm(grad[:L][act_a])), 6) if act_a.any() else 0.0,
        "grad_norm_m": round(float(np.linalg.norm(grad[L:][act_m])), 6) if act_m.any() else 0.0,
    }
    out.update(_zero_param_order_diagnostics(K, act_a & act_m))
    return out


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


def _default_chunk_size(raw_model: torch.nn.Module) -> int:
    L = len(raw_model.blocks)
    width = int(getattr(raw_model, "spec", {}).get("width", 384))
    if L > 36:
        return 5
    if L > 24 or width > 384:
        return 10
    return 25


def exact_gate_hessian_in1k(
    raw_model: torch.nn.Module,
    sub_x: torch.Tensor,
    sub_y: torch.Tensor,
    g0_val: float | Sequence[float] | None = None,
    chunk_size: int | None = None,
    return_batches: bool = False,
    save_batch_size: int = 50,
) -> tuple[float, np.ndarray, np.ndarray] | tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (val_loss, grad[2L], H[2L, 2L]) in pure IEEE float32 via double-backward.

    `g0_val` may be:
      - None: uses the model's exact per-layer `(gates_a + gates_m)` from `raw_model.spec`.
      - Sequence of length 2L: explicit per-layer gate vector `(gates_a + gates_m)`.
      - float: uniform scalar gate value (backward-compatible with earlier calls).
    When `return_batches=True`, also returns `(grad_batches, H_batches, batch_sizes)` grouped
    into batches of `save_batch_size` images so image-sampling variance can be decomposed
    directly from the saved `.npz` archive.
    """
    was_training = raw_model.training
    raw_model.eval()
    device = next(raw_model.parameters()).device
    L = len(raw_model.blocks)
    n_total = len(sub_y)
    if chunk_size is None:
        chunk_size = _default_chunk_size(raw_model)

    if g0_val is None:
        g0_list = [float(v) for v in raw_model.spec["gates_a"]] + [float(v) for v in raw_model.spec["gates_m"]]
    elif isinstance(g0_val, (int, float)):
        g0_list = [float(g0_val)] * (2 * L)
    else:
        g0_list = [float(v) for v in g0_val]
    assert len(g0_list) == 2 * L, f"Expected 2L={2*L} gates, got {len(g0_list)}"

    active_mask = [bool(blk.has_attn) for blk in raw_model.blocks] + [bool(blk.has_mlp) for blk in raw_model.blocks]
    active_idxs = [k for k, is_act in enumerate(active_mask) if is_act]

    loss_sum = 0.0
    grad_sum = torch.zeros(2 * L, dtype=torch.float64, device=device)
    hess_sum = torch.zeros((2 * L, 2 * L), dtype=torch.float64, device=device)

    grad_batches: list[np.ndarray] = []
    hess_batches: list[np.ndarray] = []
    batch_sizes: list[int] = []
    cur_g = torch.zeros(2 * L, dtype=torch.float64, device=device)
    cur_h = torch.zeros((2 * L, 2 * L), dtype=torch.float64, device=device)
    cur_n = 0

    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        torch.cuda.empty_cache()
    try:
        with sdpa_kernel(SDPBackend.MATH):
            for start in range(0, n_total, chunk_size):
                xb = sub_x[start : start + chunk_size].to(device, non_blocking=True)
                yb = sub_y[start : start + chunk_size].to(device, non_blocking=True)
                bsz = int(len(yb))

                g = torch.tensor(g0_list, dtype=torch.float32, device=device, requires_grad=True)
                logits = forward_with_gates_in1k(raw_model, xb, g)
                loss = F.cross_entropy(logits, yb, reduction="sum")
                grad = torch.autograd.grad(loss, g, create_graph=True)[0]

                loss_sum += float(loss.detach().item())
                g_f64 = grad.detach().to(torch.float64)
                grad_sum += g_f64

                h_chunk = torch.zeros((2 * L, 2 * L), dtype=torch.float64, device=device)
                for pos, k in enumerate(active_idxs):
                    retain = pos < len(active_idxs) - 1
                    row_k = torch.autograd.grad(grad[k], g, retain_graph=retain, allow_unused=True)[0]
                    if row_k is not None:
                        h_chunk[k] = row_k.detach().to(torch.float64)
                hess_sum += h_chunk

                if return_batches:
                    cur_g += g_f64
                    cur_h += h_chunk
                    cur_n += bsz
                    if cur_n >= save_batch_size or (start + chunk_size) >= n_total:
                        hb = (cur_h / cur_n).cpu().numpy()
                        hb = 0.5 * (hb + hb.T)
                        grad_batches.append((cur_g / cur_n).cpu().numpy().astype(np.float32))
                        hess_batches.append(hb.astype(np.float32))
                        batch_sizes.append(cur_n)
                        cur_g.zero_()
                        cur_h.zero_()
                        cur_n = 0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        if was_training:
            raw_model.train()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mean_loss = loss_sum / n_total
    mean_grad = (grad_sum / n_total).cpu().numpy()
    mean_hess = (hess_sum / n_total).cpu().numpy()
    asym = float(np.max(np.abs(mean_hess - mean_hess.T)))
    rel_asym = asym / max(1.0, float(np.max(np.abs(mean_hess))))
    assert rel_asym < 1e-4, f"Hessian relative asymmetry too large: {rel_asym} (abs={asym})"
    mean_hess = 0.5 * (mean_hess + mean_hess.T)
    if return_batches:
        return (
            mean_loss,
            mean_grad,
            mean_hess,
            np.stack(grad_batches, axis=0),
            np.stack(hess_batches, axis=0),
            np.asarray(batch_sizes, dtype=np.int32),
        )
    return mean_loss, mean_grad, mean_hess


def build_val_subset_in1k(
    val_ds: Any,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    n_samples: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic class-strided, deterministically shuffled subset of internal val set.

    Shuffling ensures each 50-image batch is an i.i.d. sample across all 1,000 classes so
    batch-to-batch Hessian variance directly estimates image-sampling uncertainty.
    """
    n_avail = len(val_ds)
    n_take = min(n_samples, n_avail)
    idxs = np.linspace(0, n_avail - 1, n_take, dtype=int)
    rng = np.random.default_rng(20261201)
    idxs = rng.permutation(idxs).tolist()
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
    n_samples: int = 1000,
    chunk_size: int | None = None,
    save_batch_size: int = 50,
) -> dict[str, Any]:
    """Measure and incrementally persist exact 2L x 2L gate Hessian + per-batch Hessians at `epoch`."""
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
    gates_a = [float(x) for x in raw_model.spec["gates_a"]]
    gates_m = [float(x) for x in raw_model.spec["gates_m"]]
    active_a = [bool(blk.has_attn) for blk in raw_model.blocks]
    active_m = [bool(blk.has_mlp) for blk in raw_model.blocks]

    sub_x, sub_y = build_val_subset_in1k(val_ds, mean_t, std_t, n_samples=n_samples)
    h_loss, grad, H, grad_b, H_b, b_sizes = exact_gate_hessian_in1k(
        raw_model,
        sub_x,
        sub_y,
        g0_val=gates_a + gates_m,
        chunk_size=chunk_size,
        return_batches=True,
        save_batch_size=save_batch_size,
    )
    metrics = analyze_hessian(grad, H, active_a=active_a, active_m=active_m)
    metrics["epoch"] = int(epoch)
    metrics["val_ce_sub"] = round(float(h_loss), 5)
    metrics["n_samples"] = int(len(sub_y))
    metrics["n_batches"] = int(len(b_sizes))
    if len(b_sizes) >= 2:
        # Image-sampling SE across batches for delta_K and mean_K_fwd / mean_K_rev
        L = len(raw_model.blocks)
        act_a_arr = np.asarray(active_a, dtype=bool)
        act_m_arr = np.asarray(active_m, dtype=bool)
        ap_mask = np.outer(act_m_arr, act_a_arr)
        up_m = np.triu(np.ones((L, L), dtype=bool), k=1) & ap_mask
        lo_m = np.tril(np.ones((L, L), dtype=bool), k=-1) & ap_mask
        b_fwd = np.array([float(np.mean((-hb[L:, :L])[up_m])) for hb in H_b]) if up_m.any() else np.array([])
        b_rev = np.array([float(np.mean((-hb[L:, :L])[lo_m])) for hb in H_b]) if lo_m.any() else np.array([])
        if b_fwd.size >= 2 and b_rev.size >= 2:
            b_dk = b_fwd - b_rev
            metrics["img_se_delta_K"] = round(float(np.std(b_dk, ddof=1) / np.sqrt(len(b_dk))), 6)
            metrics["img_se_K_fwd"] = round(float(np.std(b_fwd, ddof=1) / np.sqrt(len(b_fwd))), 6)
            metrics["img_se_K_rev"] = round(float(np.std(b_rev, ddof=1) / np.sqrt(len(b_rev))), 6)
    metrics["hessian_s"] = round(time.monotonic() - t0, 1)

    npz_arrays: dict[str, np.ndarray] = {}
    if npz_path.is_file():
        with np.load(npz_path) as existing:
            for k in existing.files:
                npz_arrays[k] = existing[k]
    npz_arrays["gates_a"] = np.asarray(gates_a, dtype=np.float32)
    npz_arrays["gates_m"] = np.asarray(gates_m, dtype=np.float32)
    npz_arrays["active_a"] = np.asarray(active_a, dtype=np.bool_)
    npz_arrays["active_m"] = np.asarray(active_m, dtype=np.bool_)
    npz_arrays[f"grad_ep{epoch}"] = grad
    npz_arrays[f"H_ep{epoch}"] = H
    npz_arrays[f"grad_batches_ep{epoch}"] = grad_b
    npz_arrays[f"H_batches_ep{epoch}"] = H_b
    npz_arrays[f"batch_sizes_ep{epoch}"] = b_sizes
    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, **npz_arrays)
    tmp_npz.replace(npz_path)

    ckpts[str(epoch)] = metrics
    out_rec = {
        "arm": arm,
        "seed": seed,
        "depth": len(raw_model.blocks),
        "g0": float(gates_a[0]),
        "gates_a": gates_a,
        "gates_m": gates_m,
        "active_a": active_a,
        "active_m": active_m,
        "n_samples": int(len(sub_y)),
        "checkpoints": ckpts,
    }
    tmp_json = json_path.with_suffix(".tmp.json")
    tmp_json.write_text(json.dumps(out_rec, indent=2))
    tmp_json.replace(json_path)

    p_str = f"{100*metrics['paired_order_frac']:.1f}%" if metrics.get("paired_order_frac") is not None else "n/a"
    t_str = f"{100*metrics['triad_pos_frac']:.1f}%" if metrics.get("triad_pos_frac") is not None else "n/a"
    m_str = f"{100*metrics['minor_pos_frac']:.1f}%" if metrics.get("minor_pos_frac") is not None else "n/a"
    print(
        f"[hessian] {arm}-s{seed} ep={epoch:3d} | paired={p_str} triad={t_str} minor={m_str} "
        f"fwd={metrics['mean_K_M_before_A']} rev={metrics['mean_K_A_before_M']} ({metrics['hessian_s']}s)",
        flush=True,
    )
    return metrics
