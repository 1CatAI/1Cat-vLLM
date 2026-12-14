# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare SM70 cooperative EXL3 kernels against the M=8 path."""

from contextlib import suppress

import pytest
import torch

with suppress(ModuleNotFoundError):
    import vllm._C  # noqa: F401


@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(torch.ops._C, "exl3_moe_group_out"),
    reason="needs CUDA and EXL3 MoE SM70 kernels",
)
@pytest.mark.parametrize("K", [4, 5])
@pytest.mark.parametrize("T", [48, 1024, 2048])
def test_exl3_coop_m32_m64_matches_m8(K: int, T: int):
    dev = torch.device("cuda:0")
    torch.manual_seed(123 + K * 1000 + T)
    E, H, inter, topk = 128, 2560, 640, 10
    S = T * topk
    inv_s = 1.0 / (128.0**0.5)

    w13_g = torch.randint(
        -32768, 32767, (E, H // 16, inter // 16, 16 * K), dtype=torch.int16, device=dev
    )
    w13_u = torch.randint(
        -32768, 32767, (E, H // 16, inter // 16, 16 * K), dtype=torch.int16, device=dev
    )
    w2 = torch.randint(
        -32768, 32767, (E, inter // 16, H // 16, 16 * K), dtype=torch.int16, device=dev
    )
    suh_g = (
        torch.where(torch.rand((E, H), device=dev) > 0.5, 1.0, -1.0) * inv_s
    ).half()
    suh_u = (
        torch.where(torch.rand((E, H), device=dev) > 0.5, 1.0, -1.0) * inv_s
    ).half()
    svh_g = (
        torch.where(torch.rand((E, inter), device=dev) > 0.5, 1.0, -1.0) * inv_s
    ).half()
    svh_u = (
        torch.where(torch.rand((E, inter), device=dev) > 0.5, 1.0, -1.0) * inv_s
    ).half()
    w2_suh = (
        torch.where(torch.rand((E, inter), device=dev) > 0.5, 1.0, -1.0) * inv_s
    ).half()
    w2_svh = (
        torch.where(torch.rand((E, H), device=dev) > 0.5, 1.0, -1.0) * inv_s
    ).half()

    x = torch.randn((T, H), dtype=torch.float16, device=dev) * 0.1
    raw_ids = torch.randint(0, 512, (T, topk), dtype=torch.int32, device=dev)
    ids = torch.where(raw_ids < E, raw_ids, torch.full_like(raw_ids, -1))
    w = torch.rand((T, topk), dtype=torch.float32, device=dev)

    xg = torch.empty((S, H), dtype=torch.float16, device=dev)
    xu = torch.empty((S, H), dtype=torch.float16, device=dev)
    torch.ops._C.exl3_moe_pre_out(xg, xu, x, ids, suh_g, suh_u)

    def run_m(gm: int):
        G = S // gm + min(E, S)
        gexp = torch.empty((G,), dtype=torch.int32, device=dev)
        rows = torch.empty((G, gm), dtype=torch.int32, device=dev)
        yg = torch.empty((S, inter), dtype=torch.float32, device=dev)
        yu = torch.empty((S, inter), dtype=torch.float32, device=dev)
        hd = torch.empty((S, inter), dtype=torch.float16, device=dev)
        yd = torch.empty((S, H), dtype=torch.float32, device=dev)
        out = torch.empty((T, H), dtype=torch.float32, device=dev)
        torch.ops._C.exl3_moe_group_out(gexp, rows, ids.reshape(-1), E)
        torch.ops._C.exl3_moe_gemv_out(
            yg, yu, xg, xu, w13_g, w13_u, gexp, rows, False, 1
        )
        torch.ops._C.exl3_moe_mid_out(hd, yg, yu, ids, svh_g, svh_u, w2_suh, 0.0, 1)
        torch.ops._C.exl3_moe_gemv_out(
            yd, None, hd, None, w2, None, gexp, rows, False, 1
        )
        torch.ops._C.exl3_moe_post_out(out, yd, ids, w, w2_svh, 1)
        return yg, out

    yg_ref, out_ref = run_m(8)
    mask = ids.reshape(-1) >= 0
    yg_scale = max(float(yg_ref[mask].abs().max().item()), 1e-6)
    out_scale = max(float(out_ref.abs().max().item()), 1e-6)

    for gm in (16, 32, 64):
        yg, out = run_m(gm)
        yg_rel = float((yg[mask] - yg_ref[mask]).abs().max().item()) / yg_scale
        out_rel = float((out - out_ref).abs().max().item()) / out_scale
        assert yg_rel < 1e-4, f"K={K} T={T} M={gm} yg_rel={yg_rel}"
        assert out_rel < 5e-4, f"K={K} T={T} M={gm} out_rel={out_rel}"


def test_round_robin_admitted_for_non_all2all_ep():
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        determine_expert_map,
        determine_expert_placement_strategy,
    )

    cfg = SimpleNamespace(
        use_all2all_kernels=False,
        needs_round_robin_routing_tables=False,
        all2all_backend="none",
    )
    assert (
        determine_expert_placement_strategy("round_robin", cfg, None, 0, False)
        == "linear"
    )
    assert (
        determine_expert_placement_strategy(
            "round_robin", cfg, None, 0, False, exl3_experts=True
        )
        == "round_robin"
    )
    assert (
        determine_expert_placement_strategy("round_robin", cfg, None, 1, False)
        == "linear"
    )
    assert (
        determine_expert_placement_strategy("round_robin", cfg, None, 0, True)
        == "linear"
    )
    local_e, emap, _ = determine_expert_map(4, 2, 512, "round_robin")
    assert local_e == 128 and emap is not None
    assert (
        int(emap[2].item()) == 0
        and int(emap[6].item()) == 1
        and int(emap[0].item()) == -1
    )
