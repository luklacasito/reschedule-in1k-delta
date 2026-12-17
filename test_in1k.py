"""Unit tests for ImageNet-1K DeiT-S Reschedule models (iso-FLOP, skipping, gate conservation)."""
import math
import torch

from models import DeiTSmall, build_arm_spec, count_block_flops_and_params


def test_iso_flop_and_skip_accounting():
    u_spec = build_arm_spec("uniform")
    g_spec = build_arm_spec("gamma_cap")
    s_spec = build_arm_spec("skip25")
    sr_spec = build_arm_spec("skip25_rev")

    u_stats = count_block_flops_and_params(u_spec)
    g_stats = count_block_flops_and_params(g_spec)
    s_stats = count_block_flops_and_params(s_spec)
    sr_stats = count_block_flops_and_params(sr_spec)

    # Bit-for-bit identical block params & FLOPs for uniform vs gamma_cap
    assert u_stats["block_params"] == g_stats["block_params"], (u_stats, g_stats)
    assert abs(u_stats["block_gflops"] - g_stats["block_gflops"]) < 1e-9, (u_stats, g_stats)

    # Exact 0.75x block params & FLOPs for skip25 and skip25_rev
    assert s_stats["block_params"] == sr_stats["block_params"]
    assert abs(s_stats["block_params"] / u_stats["block_params"] - 0.75) < 1e-9
    assert abs(s_stats["block_gflops"] / u_stats["block_gflops"] - 0.75) < 1e-9

    # Exact discrete RMS gate conservation: sum(g_a^2) == sum(g_m^2) == 1.0
    for name in ("uniform", "scalar_gamma0", "gamma_cap", "gamma_cap_unif", "skip25", "skip25_rev"):
        sp = build_arm_spec(name)
        assert abs(sum(x * x for x in sp["gates_a"]) - 1.0) < 1e-9, name
        assert abs(sum(x * x for x in sp["gates_m"]) - 1.0) < 1e-9, name

    # Verify total nn.Module parameter counts match exactly
    m_u = DeiTSmall("uniform")
    m_g = DeiTSmall("gamma_cap")
    m_s = DeiTSmall("skip25")
    pu = sum(p.numel() for p in m_u.parameters())
    pg = sum(p.numel() for p in m_g.parameters())
    ps = sum(p.numel() for p in m_s.parameters())
    assert pu == pg, f"Param mismatch: uniform={pu} vs gamma_cap={pg}"
    assert ps < pu
    print(f"Params: uniform={pu:,} gamma_cap={pg:,} skip25={ps:,} ({ps/pu:.3f}x)")


def test_forward_backward_all_arms():
    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([10, 500])
    for arm in ("uniform", "gamma_cap", "skip25", "skip25_rev"):
        m = DeiTSmall(arm, drop_path_rate=0.1)
        m.train()
        out = m(x)
        assert out.shape == (2, 1000)
        loss = torch.nn.functional.cross_entropy(out, y)
        loss.backward()
        assert torch.isfinite(loss)
        grad_norm = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
        assert grad_norm > 0


def test_per_image_random_erasing():
    import numpy as np
    from train import load_index_starts_lengths, random_erasing_per_image

    torch.manual_seed(0)
    x = torch.ones(32, 3, 64, 64)
    y = random_erasing_per_image(x, p=0.5, value=0.0)
    assert y.shape == x.shape
    erased_per_img = (y[:, 0] == 0.0).flatten(1).any(dim=1)
    # Per-image erasing should erase some images and leave others untouched, with distinct masks
    assert 0 < int(erased_per_img.sum()) < 32
    erased_masks = (y[erased_per_img, 0] == 0.0)
    if len(erased_masks) >= 2:
        assert not torch.equal(erased_masks[0], erased_masks[1])

    s, l = load_index_starts_lengths({"offsets": np.array([0, 10, 35], dtype=np.int64)})
    assert s.tolist() == [0, 10] and l.tolist() == [10, 25]


if __name__ == "__main__":
    test_iso_flop_and_skip_accounting()
    test_forward_backward_all_arms()
    test_per_image_random_erasing()
    print("ALL TESTS PASSED")
