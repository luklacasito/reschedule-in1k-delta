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


def test_new_scale_and_horizon_arms():
    # ViT-B/16 (width=768, 12 heads, MLP 3072, ~86.6M params)
    vu = build_arm_spec("vitb_uniform")
    vg = build_arm_spec("vitb_gamma_cap")
    vs = build_arm_spec("vitb_skip25_iso133")
    vu_s = count_block_flops_and_params(vu)
    vg_s = count_block_flops_and_params(vg)
    vs_s = count_block_flops_and_params(vs)
    assert vu_s["block_params"] == vg_s["block_params"]
    assert abs(vu_s["block_gflops"] - vg_s["block_gflops"]) < 1e-9
    assert abs(vs_s["block_gflops"] / vu_s["block_gflops"] - 0.75) < 1e-9
    mv = DeiTSmall("vitb_gamma_cap")
    n_vitb = sum(p.numel() for p in mv.parameters())
    assert 85_000_000 < n_vitb < 88_000_000, f"Unexpected ViT-B params: {n_vitb:,}"

    # 300-epoch prefix + iso-FLOP skip25_iso400
    e_u = build_arm_spec("ep300_uniform")
    e_s = build_arm_spec("ep300_skip25_iso400")
    assert abs(count_block_flops_and_params(e_s)["block_gflops"] / count_block_flops_and_params(e_u)["block_gflops"] - 0.75) < 1e-9

    # L=36 equal-compute shallow control (22 blocks == 36 - round(0.375*36)) and LayerScale
    d36_s = build_arm_spec("d36_skip375_iso160")
    d36_22 = build_arm_spec("d36_unit_depth22_iso160")
    assert sum(d36_s["has_attn"]) == 22 and sum(d36_s["has_mlp"]) == 22
    assert count_block_flops_and_params(d36_s)["block_params"] == count_block_flops_and_params(d36_22)["block_params"]
    d36_ls = build_arm_spec("d36_layerscale")
    assert d36_ls["depth"] == 36 and d36_ls["layerscale_init"] == 1e-4

    # L=64 (d64_*) iso-FLOP, skip375 (40 active), and 40-block shallow control
    d64_u = build_arm_spec("d64_uniform")
    d64_g = build_arm_spec("d64_gamma_cap")
    d64_s = build_arm_spec("d64_skip375_iso160")
    d64_40 = build_arm_spec("d64_unit_depth40_iso160")
    assert d64_u["depth"] == 64 and d64_g["depth"] == 64
    assert count_block_flops_and_params(d64_u)["block_params"] == count_block_flops_and_params(d64_g)["block_params"]
    assert sum(d64_s["has_attn"]) == 40 and sum(d64_s["has_mlp"]) == 40
    assert count_block_flops_and_params(d64_s)["block_params"] == count_block_flops_and_params(d64_40)["block_params"]
    assert build_arm_spec("d64_layerscale")["layerscale_init"] == 1e-4

    # Forward/backward smoke on ViT-B/16
    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([1, 2])
    for arm in ("vitb_gamma_cap", "vitb_skip25_iso133", "vitb_layerscale", "ep300_skip25_iso400", "d36_unit_depth22_iso160"):
        m = DeiTSmall(arm, drop_path_rate=0.1)
        out = m(x)
        assert out.shape == (2, 1000)
        loss = torch.nn.functional.cross_entropy(out, y)
        loss.backward()
        assert torch.isfinite(loss)
    print(f"New arms OK: ViT-B/16 params={n_vitb:,} ({vu_s['block_gflops']:.2f} block GFLOPs)")


def test_gate_hessian_gamma_cap_and_skip():
    import numpy as np
    from gate_hessian_in1k import analyze_hessian, exact_gate_hessian_in1k

    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([10, 500])
    for arm in ("uniform", "gamma_cap", "skip25"):
        m = DeiTSmall(arm)
        loss, grad, H, gb, Hb, bs = exact_gate_hessian_in1k(
            m, x, y, g0_val=None, chunk_size=1, return_batches=True, save_batch_size=1
        )
        L = len(m.blocks)
        assert np.isfinite(loss)
        assert grad.shape == (2 * L,) and np.all(np.isfinite(grad))
        assert H.shape == (2 * L, 2 * L) and np.all(np.isfinite(H))
        assert Hb.shape == (2, 2 * L, 2 * L) and bs.tolist() == [1, 1]
        assert np.allclose(Hb.mean(axis=0), H, atol=1e-5)
        assert np.allclose(gb.mean(axis=0), grad, atol=1e-5)
        assert np.allclose(H, H.T, atol=1e-6)
        act_a = [bool(b.has_attn) for b in m.blocks]
        act_m = [bool(b.has_mlp) for b in m.blocks]
        for i in range(L):
            if not act_a[i]:
                assert grad[i] == 0.0 and np.all(H[i, :] == 0.0) and np.all(H[:, i] == 0.0)
            if not act_m[i]:
                assert grad[L + i] == 0.0 and np.all(H[L + i, :] == 0.0) and np.all(H[:, L + i] == 0.0)
        metrics = analyze_hessian(grad, H, active_a=act_a, active_m=act_m)
        assert metrics["n_both_active_blocks"] >= 6
        assert 0.0 <= metrics["paired_order_frac"] <= 1.0
        assert 0.0 <= metrics["triad_pos_frac"] <= 1.0
        assert 0.0 <= metrics["minor_pos_frac"] <= 1.0
        print(
            f"Hessian OK ({arm}): paired={metrics['paired_order_frac']} "
            f"triad={metrics['triad_pos_frac']} minor={metrics['minor_pos_frac']}"
        )


def test_skip_varwidth_exact_iso_flop():
    pairs = [
        ("skip25_iso133", "skip25_varwidth_iso133"),
        ("d24_skip375_iso160", "d24_skip375_varwidth_iso160"),
        ("d36_skip375_iso160", "d36_skip375_varwidth_iso160"),
        ("d64_skip375_iso160", "d64_skip375_varwidth_iso160"),
        ("vitb_skip25_iso133", "vitb_skip25_varwidth_iso133"),
        ("ep300_skip25_iso400", "ep300_skip25_varwidth_iso400"),
    ]
    for base_arm, vw_arm in pairs:
        b_sp = build_arm_spec(base_arm)
        v_sp = build_arm_spec(vw_arm)
        b_st = count_block_flops_and_params(b_sp)
        v_st = count_block_flops_and_params(v_sp)
        assert b_st["block_params"] == v_st["block_params"], (vw_arm, b_st, v_st)
        assert abs(b_st["block_gflops"] - v_st["block_gflops"]) < 1e-9, (vw_arm, b_st, v_st)
        # Verify widths actually vary across surviving sublayers
        act_h = [h for h in v_sp["heads"] if h > 0]
        act_m = [m for m in v_sp["mlp_dims"] if m > 0]
        assert min(act_h) < max(act_h) and min(act_m) < max(act_m), (vw_arm, act_h, act_m)
    m_b = DeiTSmall("d24_skip375_iso160")
    m_v = DeiTSmall("d24_skip375_varwidth_iso160")
    assert sum(p.numel() for p in m_b.parameters()) == sum(p.numel() for p in m_v.parameters())
    x = torch.randn(2, 3, 224, 224)
    out = m_v(x)
    assert out.shape == (2, 1000) and torch.isfinite(out).all()
    print(f"skip+varwidth OK: exact parity across all {len(pairs)} depth/scale pairs")


if __name__ == "__main__":
    test_iso_flop_and_skip_accounting()
    test_forward_backward_all_arms()
    test_new_scale_and_horizon_arms()
    test_skip_varwidth_exact_iso_flop()
    test_per_image_random_erasing()
    test_gate_hessian_gamma_cap_and_skip()
    print("ALL TESTS PASSED")
