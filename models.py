"""Native Hopper-optimized DeiT-S (12x384) models with FlashAttention SDPA,
zero-calibration gamma-cosine gates, iso-FLOP gamma_cap widths, and whole-sublayer skipping.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def gamma_multipliers(depth: int, gamma: float) -> Tuple[List[float], List[float]]:
    """Exact discrete-RMS midpoint multipliers h_{A,gamma}^l, h_{M,gamma}^l."""
    theta = math.atan(gamma)
    omega = math.pi / 2.0 - 2.0 * theta
    h_a, h_m = [], []
    for ell in range(depth):
        s = (ell + 0.5) / depth
        h_a.append(math.sqrt(2.0) * math.sin(omega * s + theta))
        h_m.append(math.sqrt(2.0) * math.cos(omega * s + theta))
    return h_a, h_m


def allocate_integer_budget(
    weights: List[float],
    total: int,
    step: int = 1,
    min_units: int = 1,
) -> List[int]:
    """Largest-remainder integer allocation summing exactly to `total` in multiples of `step`."""
    assert total % step == 0, f"total={total} must be a multiple of step={step}"
    n = len(weights)
    total_units = total // step
    assert total_units >= n * min_units
    rem_units = total_units - n * min_units
    w_sum = sum(weights)
    raw = [rem_units * (w / w_sum) for w in weights]
    floors = [int(math.floor(x)) for x in raw]
    deficit = rem_units - sum(floors)
    order = sorted(range(n), key=lambda i: (raw[i] - floors[i], weights[i]), reverse=True)
    for i in order[:deficit]:
        floors[i] += 1
    alloc = [(min_units + f) * step for f in floors]
    assert sum(alloc) == total
    return alloc


def build_arm_spec(arm: str, depth: int = 12, base_heads: int = 6, base_mlp: int = 1536) -> Dict:
    """Return exact per-layer heads, mlp_dims, active masks, and scalar residual gates."""
    if arm.endswith("_dp03"):
        spec = build_arm_spec(arm[:-5], depth=depth, base_heads=base_heads, base_mlp=base_mlp)
        spec["arm"] = arm
        spec["drop_path_rate"] = 0.3
        return spec
    if arm.startswith("ep300_"):
        spec = build_arm_spec(arm[6:], depth=depth, base_heads=base_heads, base_mlp=base_mlp)
        spec["arm"] = arm
        return spec
    if arm.startswith("vitb_"):
        spec = build_arm_spec(arm[5:], depth=depth, base_heads=12, base_mlp=3072)
        spec["arm"] = arm
        spec["dim"] = 768
        spec["base_heads"] = 12
        spec["base_mlp"] = 3072
        return spec
    if arm.startswith("d24_"):
        spec = build_arm_spec(arm[4:], depth=24, base_heads=base_heads, base_mlp=base_mlp)
        spec["arm"] = arm
        return spec
    if arm.startswith("d36_"):
        spec = build_arm_spec(arm[4:], depth=36, base_heads=base_heads, base_mlp=base_mlp)
        spec["arm"] = arm
        return spec
    if arm.startswith("d64_"):
        spec = build_arm_spec(arm[4:], depth=64, base_heads=base_heads, base_mlp=base_mlp)
        spec["arm"] = arm
        return spec

    base_scale = 1.0 / math.sqrt(depth)

    if arm == "uniform":
        return dict(
            arm=arm,
            depth=depth,
            heads=[base_heads] * depth,
            mlp_dims=[base_mlp] * depth,
            has_attn=[True] * depth,
            has_mlp=[True] * depth,
            gates_a=[base_scale] * depth,
            gates_m=[base_scale] * depth,
        )

    if arm == "unit_uniform":
        # True standard unscaled Pre-LN DeiT-S (x + f(x), literal gate = 1.0)
        return dict(
            arm=arm,
            depth=depth,
            heads=[base_heads] * depth,
            mlp_dims=[base_mlp] * depth,
            has_attn=[True] * depth,
            has_mlp=[True] * depth,
            gates_a=[1.0] * depth,
            gates_m=[1.0] * depth,
        )

    if arm == "layerscale":
        # Standard CaiT / DeiT-III LayerScale (init=1e-4 learnable per-channel diagonal)
        return dict(
            arm=arm,
            depth=depth,
            heads=[base_heads] * depth,
            mlp_dims=[base_mlp] * depth,
            has_attn=[True] * depth,
            has_mlp=[True] * depth,
            gates_a=[1.0] * depth,
            gates_m=[1.0] * depth,
            layerscale_init=1e-4,
        )

    if arm == "unif_depth9":
        # Exact 0.75x iso-parameter / iso-FLOP 9-block uniform DeiT-S control for skip25
        d9 = 9
        s9 = 1.0 / math.sqrt(d9)
        return dict(
            arm=arm,
            depth=d9,
            heads=[base_heads] * d9,
            mlp_dims=[base_mlp] * d9,
            has_attn=[True] * d9,
            has_mlp=[True] * d9,
            gates_a=[s9] * d9,
            gates_m=[s9] * d9,
        )

    if arm in ("unit_depth9", "unit_depth9_iso133"):
        # Standard x+f(x) 9-block iso-parameter / iso-FLOP control for L=12 skip25
        d9 = 9
        return dict(
            arm=arm,
            depth=d9,
            heads=[base_heads] * d9,
            mlp_dims=[base_mlp] * d9,
            has_attn=[True] * d9,
            has_mlp=[True] * d9,
            gates_a=[1.0] * d9,
            gates_m=[1.0] * d9,
        )

    if arm in ("unit_depth15", "unit_depth15_iso160"):
        # Standard x+f(x) 15-block iso-parameter / iso-FLOP control for L=24 skip375
        d15 = 15
        return dict(
            arm=arm,
            depth=d15,
            heads=[base_heads] * d15,
            mlp_dims=[base_mlp] * d15,
            has_attn=[True] * d15,
            has_mlp=[True] * d15,
            gates_a=[1.0] * d15,
            gates_m=[1.0] * d15,
        )

    if arm in ("uniform_depth15", "uniform_depth15_iso160"):
        # Depth-scaled 1/sqrt(15) 15-block iso-parameter / iso-FLOP control for L=24 skip375
        d15 = 15
        g15 = 1.0 / math.sqrt(d15)
        return dict(
            arm=arm,
            depth=d15,
            heads=[base_heads] * d15,
            mlp_dims=[base_mlp] * d15,
            has_attn=[True] * d15,
            has_mlp=[True] * d15,
            gates_a=[g15] * d15,
            gates_m=[g15] * d15,
        )

    if arm in ("unit_depth22", "unit_depth22_iso160"):
        # Standard x+f(x) 22-block iso-parameter / iso-FLOP control for L=36 skip375 (36 - round(0.375*36) = 22)
        d22 = 22
        return dict(
            arm=arm,
            depth=d22,
            heads=[base_heads] * d22,
            mlp_dims=[base_mlp] * d22,
            has_attn=[True] * d22,
            has_mlp=[True] * d22,
            gates_a=[1.0] * d22,
            gates_m=[1.0] * d22,
        )

    if arm in ("uniform_depth22", "uniform_depth22_iso160"):
        # Depth-scaled 1/sqrt(22) 22-block iso-parameter / iso-FLOP control for L=36 skip375
        d22 = 22
        g22 = 1.0 / math.sqrt(d22)
        return dict(
            arm=arm,
            depth=d22,
            heads=[base_heads] * d22,
            mlp_dims=[base_mlp] * d22,
            has_attn=[True] * d22,
            has_mlp=[True] * d22,
            gates_a=[g22] * d22,
            gates_m=[g22] * d22,
        )

    if arm in ("unit_depth40", "unit_depth40_iso160"):
        # Standard x+f(x) 40-block iso-parameter / iso-FLOP control for L=64 skip375 (64 - 24 = 40)
        d40 = 40
        return dict(
            arm=arm,
            depth=d40,
            heads=[base_heads] * d40,
            mlp_dims=[base_mlp] * d40,
            has_attn=[True] * d40,
            has_mlp=[True] * d40,
            gates_a=[1.0] * d40,
            gates_m=[1.0] * d40,
        )

    if arm == "scalar_gamma0":
        ha, hm = gamma_multipliers(depth, 0.0)
        return dict(
            arm=arm,
            depth=depth,
            heads=[base_heads] * depth,
            mlp_dims=[base_mlp] * depth,
            has_attn=[True] * depth,
            has_mlp=[True] * depth,
            gates_a=[base_scale * x for x in ha],
            gates_m=[base_scale * x for x in hm],
        )

    if arm in ("gamma_cap", "gamma_cap_unif", "gamma_cap_rev", "gamma_cap_rms_cal", "gamma_cap_reg4", "mlp_only_taper", "gamma_w_rev_g", "rev_w_gamma_g"):
        gamma = 0.25
        ha, hm = gamma_multipliers(depth, gamma)
        wa = [x * x for x in ha]
        wm = [x * x for x in hm]
        heads = allocate_integer_budget(wa, total=depth * base_heads, step=1, min_units=1)
        # Multiple of 64 for Hopper Tensor Core alignment
        mlps = allocate_integer_budget(wm, total=depth * base_mlp, step=64, min_units=2)
        if arm == "gamma_cap_rev":
            heads = list(reversed(heads))
            mlps = list(reversed(mlps))
            ha, hm = list(reversed(ha)), list(reversed(hm))
        elif arm == "mlp_only_taper":
            # Benchmark vs Tapered Language Models: uniform attention + cosine MLP widths & gates
            heads = [base_heads] * depth
            ha = [1.0] * depth
        elif arm == "gamma_w_rev_g":
            # Deliberate width-variance misalignment: forward cosine widths + reversed gates
            ha, hm = list(reversed(ha)), list(reversed(hm))
        elif arm == "rev_w_gamma_g":
            # Deliberate width-variance misalignment: reversed widths + forward cosine gates
            heads = list(reversed(heads))
            mlps = list(reversed(mlps))
        if arm == "gamma_cap_unif":
            ga = [base_scale] * depth
            gm = [base_scale] * depth
        else:
            ga = [base_scale * x for x in ha]
            gm = [base_scale * x for x in hm]
        return dict(
            arm=arm,
            depth=depth,
            heads=heads,
            mlp_dims=mlps,
            has_attn=[True] * depth,
            has_mlp=[True] * depth,
            gates_a=ga,
            gates_m=gm,
            rms_calibrate=(arm == "gamma_cap_rms_cal"),
            n_regs=(4 if arm == "gamma_cap_reg4" else 0),
        )

    if arm in (
        "skip25", "skip25_iso133", "skip25_iso400", "skip25_unif", "skip25_rev", "skip25_rms_cal",
        "skip25_varwidth", "skip25_varwidth_iso133", "skip25_varwidth_iso400",
        "skip33", "skip33_xattn_k1", "skip33_xattn_k5_reg4",
        "skip375", "skip375_iso160", "skip375_rev", "skip375_xattn_k5_reg4",
        "skip375_varwidth", "skip375_varwidth_iso160",
        "skip50",
    ):
        n_del = depth // 4 if "25" in arm else (depth // 3 if "33" in arm else (int(round(0.375 * depth)) if "375" in arm else depth // 2))
        ha, hm = gamma_multipliers(depth, 0.0)
        if arm.endswith("_rev"):
            has_attn = [i < depth - n_del for i in range(depth)]
            has_mlp = [i >= n_del for i in range(depth)]
            ha, hm = list(reversed(ha)), list(reversed(hm))
        else:
            has_attn = [i >= n_del for i in range(depth)]
            has_mlp = [i < depth - n_del for i in range(depth)]

        if arm == "skip25_unif":
            n_act = depth - n_del
            ga = [1.0 / math.sqrt(n_act) if ok else 0.0 for ok in has_attn]
            gm = [1.0 / math.sqrt(n_act) if ok else 0.0 for ok in has_mlp]
        else:
            raw_a = [ha[i] if has_attn[i] else 0.0 for i in range(depth)]
            raw_m = [hm[i] if has_mlp[i] else 0.0 for i in range(depth)]
            na = math.sqrt(sum(x * x for x in raw_a))
            nm = math.sqrt(sum(x * x for x in raw_m))
            ga = [x / na for x in raw_a]
            gm = [x / nm for x in raw_m]

        if "varwidth" in arm:
            # Redistribute the surviving sublayers' exact head & MLP budgets along g^2
            act_a = [i for i, ok in enumerate(has_attn) if ok]
            act_m = [i for i, ok in enumerate(has_mlp) if ok]
            alloc_a = allocate_integer_budget([ga[i] * ga[i] for i in act_a], total=len(act_a) * base_heads, step=1, min_units=1)
            alloc_m = allocate_integer_budget([gm[i] * gm[i] for i in act_m], total=len(act_m) * base_mlp, step=64, min_units=2)
            heads = [0] * depth
            mlps = [0] * depth
            for i, v in zip(act_a, alloc_a):
                heads[i] = v
            for i, v in zip(act_m, alloc_m):
                mlps[i] = v
        else:
            heads = [base_heads if ok else 0 for ok in has_attn]
            mlps = [base_mlp if ok else 0 for ok in has_mlp]

        return dict(
            arm=arm,
            depth=depth,
            heads=heads,
            mlp_dims=mlps,
            has_attn=has_attn,
            has_mlp=has_mlp,
            gates_a=ga,
            gates_m=gm,
            rms_calibrate=(arm == "skip25_rms_cal"),
            xattn_start=(depth - n_del if "xattn" in arm else None),
            n_regs=(4 if arm.endswith("_reg4") else 0),
        )

    raise ValueError(f"Unknown arm: {arm}")


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        # Out-of-place rand < keep_prob avoids PyTorch 2.12 Inductor bug on aten.bernoulli_.float
        mask = (torch.rand(shape, dtype=torch.float32, device=x.device) < keep_prob).to(x.dtype)
        return x * (mask * (1.0 / keep_prob))


class FlashAttentionBranch(nn.Module):
    """Multi-head self-attention with fused PyTorch SDPA (FlashAttention on Hopper)."""

    def __init__(self, dim: int, num_heads: int, head_dim: int = 64):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.qkv = nn.Linear(dim, 3 * inner, bias=True)
        self.proj = nn.Linear(inner, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).reshape(B, N, self.num_heads * self.head_dim)
        return self.proj(y)


class MLPBranch(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class FlashCrossAttentionBranch(nn.Module):
    """K=1 [CLS] cross-attention over frozen patch tokens with fused PyTorch SDPA."""

    def __init__(self, dim: int, num_heads: int, head_dim: int = 64):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.q_proj = nn.Linear(dim, inner, bias=True)
        self.kv_proj = nn.Linear(dim, 2 * inner, bias=True)
        self.proj = nn.Linear(inner, dim, bias=True)

    def forward(self, cls_q: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        B, K, _ = cls_q.shape
        N = patches.shape[1]
        q = self.q_proj(cls_q).reshape(B, K, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(patches).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).reshape(B, K, self.num_heads * self.head_dim)
        return self.proj(y)


class RescheduleBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        gate_a: float,
        gate_m: float,
        drop_path: float = 0.0,
        head_dim: int = 64,
        is_xattn: bool = False,
        layerscale_init: Optional[float] = None,
    ):
        super().__init__()
        self.has_attn = num_heads > 0
        self.has_mlp = mlp_dim > 0
        self.is_xattn = bool(is_xattn)
        self.gate_a = float(gate_a)
        self.gate_m = float(gate_m)
        self.ls1 = nn.Parameter(torch.full((dim,), float(layerscale_init))) if (layerscale_init is not None and self.has_attn) else None
        self.ls2 = nn.Parameter(torch.full((dim,), float(layerscale_init))) if (layerscale_init is not None and self.has_mlp) else None
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        if self.has_attn:
            self.norm1 = nn.LayerNorm(dim, eps=1e-6)
            if self.is_xattn:
                self.norm_kv = nn.LayerNorm(dim, eps=1e-6)
                self.attn = FlashCrossAttentionBranch(dim, num_heads, head_dim=head_dim)
            else:
                self.norm_kv = None
                self.attn = FlashAttentionBranch(dim, num_heads, head_dim=head_dim)
        else:
            self.norm1 = None
            self.norm_kv = None
            self.attn = None

        if self.has_mlp:
            self.norm2 = nn.LayerNorm(dim, eps=1e-6)
            self.mlp = MLPBranch(dim, mlp_dim)
        else:
            self.norm2 = None
            self.mlp = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_attn:
            ua = self.attn(self.norm1(x)) * self.gate_a
            if self.ls1 is not None:
                ua = ua * self.ls1
            x = x + self.drop_path(ua)
        if self.has_mlp:
            um = self.mlp(self.norm2(x)) * self.gate_m
            if self.ls2 is not None:
                um = um * self.ls2
            x = x + self.drop_path(um)
        return x

    def forward_xattn(self, cls_tok: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        return cls_tok + self.drop_path(self.attn(self.norm1(cls_tok), self.norm_kv(patches)) * self.gate_a)


class DeiTSmall(nn.Module):
    """DeiT-S/16 (224x224, L=12, D=384, 6 heads of 64, MLP 1536) with Reschedule arms."""

    def __init__(
        self,
        arm: str,
        img_size: int = 224,
        patch_size: int = 16,
        num_classes: int = 1000,
        dim: int = 384,
        depth: int = 12,
        base_heads: int = 6,
        base_mlp: int = 1536,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        self.spec = build_arm_spec(arm, depth=depth, base_heads=base_heads, base_mlp=base_mlp)
        dim = int(self.spec.get("dim", dim))
        base_heads = int(self.spec.get("base_heads", base_heads))
        base_mlp = int(self.spec.get("base_mlp", base_mlp))
        self.dim = dim
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.n_regs = int(self.spec.get("n_regs", 0))
        self.reg_tokens = nn.Parameter(torch.zeros(1, self.n_regs, dim)) if self.n_regs > 0 else None
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, dim))

        eff_depth = int(self.spec["depth"])
        drop_path_rate = float(self.spec.get("drop_path_rate", drop_path_rate))
        self.xattn_start = self.spec.get("xattn_start", None)
        dpr = [drop_path_rate * i / max(eff_depth - 1, 1) for i in range(eff_depth)]
        self.blocks = nn.ModuleList([
            RescheduleBlock(
                dim=dim,
                num_heads=self.spec["heads"][i],
                mlp_dim=self.spec["mlp_dims"][i],
                gate_a=self.spec["gates_a"][i],
                gate_m=self.spec["gates_m"][i],
                drop_path=dpr[i],
                head_dim=dim // base_heads,
                is_xattn=(self.xattn_start is not None and i >= self.xattn_start),
                layerscale_init=self.spec.get("layerscale_init", None),
            )
            for i in range(eff_depth)
        ])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, num_classes)
        # Auto-enable activation checkpointing for L>=48 on <=60GB GPUs (e.g. A100-40GB); off on GH200-120GB
        self.grad_checkpoint = bool(
            eff_depth >= 48
            and torch.cuda.is_available()
            and torch.cuda.get_device_properties(0).total_memory < 60 * 1024**3
        )
        self.rms_calibrate = bool(self.spec.get("rms_calibrate", False))
        if self.rms_calibrate:
            self.register_buffer("ema_rms_a", torch.ones(eff_depth, dtype=torch.float32))
            self.register_buffer("ema_rms_m", torch.ones(eff_depth, dtype=torch.float32))
            self.register_buffer("act_a", torch.tensor([1.0 if ok else 0.0 for ok in self.spec["has_attn"]], dtype=torch.float32))
            self.register_buffer("act_m", torch.tensor([1.0 if ok else 0.0 for ok in self.spec["has_mlp"]], dtype=torch.float32))
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.reg_tokens is not None:
            nn.init.trunc_normal_(self.reg_tokens, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight.view(m.weight.shape[0], -1))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _embed_tokens(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        pat = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed[:, 1:, :]
        cls = self.cls_token.expand(B, -1, -1) + self.pos_embed[:, :1, :]
        if self.reg_tokens is not None:
            return torch.cat((cls, self.reg_tokens.expand(B, -1, -1), pat), dim=1)
        return torch.cat((cls, pat), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._embed_tokens(x)
        if not self.rms_calibrate:
            if self.xattn_start is None:
                if self.grad_checkpoint and self.training:
                    from torch.utils.checkpoint import checkpoint
                    for blk in self.blocks:
                        x = checkpoint(blk, x, use_reentrant=False)
                else:
                    for blk in self.blocks:
                        x = blk(x)
                x = self.norm(x)
                return self.head(x[:, 0])
            cls_tok: Optional[torch.Tensor] = None
            patches: Optional[torch.Tensor] = None
            k_q = 1 + self.n_regs
            for i, blk in enumerate(self.blocks):
                if i < self.xattn_start:
                    x = blk(x)
                else:
                    if cls_tok is None:
                        cls_tok = x[:, :k_q, :]
                        patches = x[:, k_q:, :]
                    cls_tok = blk.forward_xattn(cls_tok, patches)
            return self.head(self.norm(cls_tok[:, 0]))

        # EMA realized-RMS calibration across active layers (zero compile graph breaks)
        mean_a = ((self.ema_rms_a * self.act_a).sum() / self.act_a.sum().clamp_min(1.0)).clamp_min(1e-6)
        mean_m = ((self.ema_rms_m * self.act_m).sum() / self.act_m.sum().clamp_min(1.0)).clamp_min(1e-6)
        cur_a: List[torch.Tensor] = []
        cur_m: List[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            if blk.has_attn:
                ya = blk.attn(blk.norm1(x))
                if self.training:
                    cur_a.append(ya.detach().float().pow(2).mean().sqrt())
                sa = (mean_a / self.ema_rms_a[i].clamp_min(1e-6)).to(ya.dtype)
                x = x + blk.drop_path(ya * (blk.gate_a * sa))
            elif self.training:
                cur_a.append(self.ema_rms_a[i])
            if blk.has_mlp:
                ym = blk.mlp(blk.norm2(x))
                if self.training:
                    cur_m.append(ym.detach().float().pow(2).mean().sqrt())
                sm = (mean_m / self.ema_rms_m[i].clamp_min(1e-6)).to(ym.dtype)
                x = x + blk.drop_path(ym * (blk.gate_m * sm))
            elif self.training:
                cur_m.append(self.ema_rms_m[i])
        if self.training:
            with torch.no_grad():
                self.ema_rms_a.mul_(0.95).add_(torch.stack(cur_a), alpha=0.05)
                self.ema_rms_m.mul_(0.95).add_(torch.stack(cur_m), alpha=0.05)
        x = self.norm(x)
        return self.head(x[:, 0])


def count_block_flops_and_params(spec: Dict, dim: int = 384, seq_len: int = 197, head_dim: int = 64) -> Dict[str, float]:
    """Exact dense multiply-accumulate FLOPs (2 * MACs) and linear params inside blocks."""
    dim = int(spec.get("dim", dim))
    block_params = 0
    block_flops = 0
    for nh, mlp_d in zip(spec["heads"], spec["mlp_dims"]):
        if nh > 0:
            inner = nh * head_dim
            # qkv + proj linear params (weights + biases) + LN
            block_params += (dim * 3 * inner + 3 * inner) + (inner * dim + dim) + 2 * dim
            # qkv + proj + QK^T + AV (2 * MACs)
            block_flops += 2 * seq_len * (dim * 3 * inner + inner * dim)
            block_flops += 2 * (2 * nh * seq_len * seq_len * head_dim)
        if mlp_d > 0:
            block_params += (dim * mlp_d + mlp_d) + (mlp_d * dim + dim) + 2 * dim
            block_flops += 2 * seq_len * (2 * dim * mlp_d)
    return {"block_params": block_params, "block_gflops": block_flops / 1e9}


@torch.no_grad()
def collect_layer_diagnostics(
    raw_model: "DeiTSmall",
    x_probe: torch.Tensor,
    epoch: int,
) -> Dict[str, object]:
    """Cheap (<0.15s) per-layer mechanistic telemetry on a fixed normalized probe batch."""
    was_training = raw_model.training
    raw_model.eval()
    try:
        h = raw_model._embed_tokens(x_probe)

        x_rms_l, ua_l, um_l, ra_l, rm_l = [], [], [], [], []
        cos_a_l, cos_m_l, erank_l = [], [], []
        n1_l, n2_l, pw_l, fw_l = [], [], [], []

        cls_tok: Optional[torch.Tensor] = None
        patches: Optional[torch.Tensor] = None

        def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
            af = a.float().reshape(-1, a.shape[-1])
            bf = b.float().reshape(-1, b.shape[-1])
            denom = (af.norm(dim=-1) * bf.norm(dim=-1)).clamp_min(1e-8)
            return round(float(((af * bf).sum(dim=-1) / denom).mean().item()), 4)

        def _eff_rank(t: torch.Tensor) -> float:
            m = t.float().reshape(-1, t.shape[-1])
            if m.shape[0] > 512:
                m = m[:512]
            m = m - m.mean(dim=0, keepdim=True)
            s = torch.linalg.svdvals(m)
            p = (s * s) / (s * s).sum().clamp_min(1e-12)
            ent = -(p * p.clamp_min(1e-12).log()).sum()
            return round(float(ent.exp().item()), 2)

        for i, blk in enumerate(raw_model.blocks):
            in_xattn = raw_model.xattn_start is not None and i >= raw_model.xattn_start
            if in_xattn and cls_tok is None:
                k_q = 1 + getattr(raw_model, "n_regs", 0)
                cls_tok = h[:, :k_q, :]
                patches = h[:, k_q:, :]
            cur_h = cls_tok if in_xattn else h
            xr = float(cur_h.float().pow(2).mean().sqrt().item())
            x_rms_l.append(round(xr, 4))

            if blk.has_attn:
                if in_xattn:
                    ya = blk.attn(blk.norm1(cls_tok), blk.norm_kv(patches))
                else:
                    ya = blk.attn(blk.norm1(cur_h))
                upd_a = ya * blk.gate_a
                ua = float(upd_a.float().pow(2).mean().sqrt().item())
                ca = _cos(cur_h, upd_a)
                cur_h = cur_h + upd_a
                n1 = float(blk.norm1.weight.detach().float().pow(2).mean().sqrt().item())
                pw = float(blk.attn.proj.weight.detach().float().pow(2).mean().sqrt().item())
            else:
                ua, ca, n1, pw = 0.0, 0.0, 0.0, 0.0

            if blk.has_mlp:
                ym = blk.mlp(blk.norm2(cur_h))
                upd_m = ym * blk.gate_m
                um = float(upd_m.float().pow(2).mean().sqrt().item())
                cm = _cos(cur_h, upd_m)
                cur_h = cur_h + upd_m
                n2 = float(blk.norm2.weight.detach().float().pow(2).mean().sqrt().item())
                fw = float(blk.mlp.fc2.weight.detach().float().pow(2).mean().sqrt().item())
            else:
                um, cm, n2, fw = 0.0, 0.0, 0.0, 0.0

            if in_xattn:
                cls_tok = cur_h
            else:
                h = cur_h

            ua_l.append(round(ua, 4))
            um_l.append(round(um, 4))
            ra_l.append(round(ua / max(xr, 1e-6), 4))
            rm_l.append(round(um / max(xr, 1e-6), 4))
            cos_a_l.append(ca)
            cos_m_l.append(cm)
            erank_l.append(_eff_rank(cur_h))
            n1_l.append(round(n1, 4))
            n2_l.append(round(n2, 4))
            pw_l.append(round(pw, 4))
            fw_l.append(round(fw, 4))

        return {
            "epoch": int(epoch),
            "x_rms": x_rms_l,
            "upd_a_rms": ua_l,
            "upd_m_rms": um_l,
            "rel_a": ra_l,
            "rel_m": rm_l,
            "cos_a": cos_a_l,
            "cos_m": cos_m_l,
            "eff_rank": erank_l,
            "norm1_w_rms": n1_l,
            "norm2_w_rms": n2_l,
            "proj_w_rms": pw_l,
            "fc2_w_rms": fw_l,
        }
    finally:
        if was_training:
            raw_model.train()


def init_wandb_run(project: str, run_id: str, name: str, config: Dict[str, object]):
    """Fail-safe W&B initializer with deterministic resume ID (never crashes training)."""
    try:
        import os
        import wandb
        os.environ.setdefault("WANDB_SILENT", "true")
        return wandb.init(
            entity=os.environ.get("WANDB_ENTITY") or None,
            project=os.environ.get("WANDB_PROJECT") or project,
            id=run_id,
            name=name,
            resume="allow",
            reinit="finish_previous",
            config=config,
            settings=wandb.Settings(init_timeout=30),
        )
    except Exception as exc:
        print(f"[wandb] disabled ({exc!r})", flush=True)
        return None


def log_wandb_metrics(wb_run, row: Dict[str, object], diag: Optional[Dict[str, object]] = None) -> None:
    """Fail-safe per-epoch W&B logger for scalar metrics + cheap per-layer diagnostics."""
    if wb_run is None:
        return
    try:
        ep = int(row["epoch"])
        payload = {
            "epoch": ep,
            "lr": float(row["lr"]),
            "train/loss": float(row["train_obj"]),
            "val/ce": float(row["val_ce"]),
            "val/top1": float(row["val_top1"]),
            "val/top5": float(row["val_top5"]),
            "perf/epoch_sec": float(row["sec"]),
        }
        if diag is not None:
            ua = diag["upd_a_rms"]
            um = diag["upd_m_rms"]
            tot_a = sum(ua) or 1e-8
            tot_m = sum(um) or 1e-8
            payload["diag/attn_share_early"] = sum(ua[:4]) / tot_a
            payload["diag/attn_share_late"] = sum(ua[8:]) / tot_a
            payload["diag/mlp_share_early"] = sum(um[:4]) / tot_m
            payload["diag/mlp_share_late"] = sum(um[8:]) / tot_m
            payload["diag/x_rms_final"] = diag["x_rms"][-1]
            payload["diag/eff_rank_mid"] = diag["eff_rank"][len(diag["eff_rank"]) // 2]
            payload["diag/eff_rank_final"] = diag["eff_rank"][-1]
            for i in range(len(ua)):
                payload[f"diag_layer/x_rms_L{i}"] = diag["x_rms"][i]
                payload[f"diag_layer/upd_a_L{i}"] = ua[i]
                payload[f"diag_layer/upd_m_L{i}"] = um[i]
                payload[f"diag_layer/cos_a_L{i}"] = diag["cos_a"][i]
                payload[f"diag_layer/cos_m_L{i}"] = diag["cos_m"][i]
                payload[f"diag_layer/erank_L{i}"] = diag["eff_rank"][i]
        wb_run.log(payload, step=ep)
    except Exception as exc:
        print(f"[wandb] log skipped: {exc!r}", flush=True)
