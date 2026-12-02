# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and sync-vs-overlap A/B tests for sm_70 Marlin hybrid offload & FusedMoE hooks."""

from __future__ import annotations

import argparse
import os
import time
from types import SimpleNamespace

try:
    import pytest
except ImportError:  # pragma: no cover - allow standalone execution without pytest
    pytest = None  # type: ignore[assignment]
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    int4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.sm70_marlin_hybrid_offload import (
    HybridV100OffloadEngine,
    MarlinHybridOffloadExperts,
    clear_shared_cold_slot_pools,
    maybe_enable_sm70_marlin_hybrid_offload,
    partition_marlin_moe_layer_for_hybrid_offload,
    quantize_experts_to_marlin_u4b8,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    make_wna16_moe_kernel,
)
from vllm.v1.worker.workspace import (
    init_workspace_manager,
    is_workspace_manager_initialized,
)


def _ensure_workspace_manager(device: str = "cuda:0") -> None:
    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device(device))


def _sample_zipf_routing(num_tokens: int, num_experts: int, top_k: int, seed: int = 99):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ranks = torch.arange(1, num_experts + 1, dtype=torch.float64)
    probs = ranks**-1.25
    probs /= probs.sum()
    log_p = torch.log(probs).unsqueeze(0)
    u = torch.rand((num_tokens, num_experts), generator=g, dtype=torch.float64).clamp(
        1e-12, 1.0 - 1e-12
    )
    gumbels = -torch.log(-torch.log(u))
    scores = log_p + gumbels
    ids = torch.topk(scores, k=min(top_k, num_experts), dim=1).indices.to(torch.int32)
    w = torch.softmax(scores.gather(1, ids.long()) * 0.25, dim=1).to(torch.float32)
    return ids, w


def _skip_unless_v100(min_gpus: int = 1) -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() < min_gpus:
        if pytest is not None:
            pytest.skip(f"Requires >= {min_gpus} CUDA GPUs")
        return False
    major, _minor = torch.cuda.get_device_capability(0)
    if major != 7:
        if pytest is not None:
            pytest.skip("Targets Volta (sm_70)")
        return False
    return True


def _make_mock_marlin_layer(
    num_experts: int,
    hidden: int,
    intermediate: int,
    *,
    group_size: int = 128,
    layer_id: int = 0,
    seed: int = 13,
    compressed_tensors_layout: bool = False,
):
    torch.manual_seed(seed)
    w1_chunks, w2_chunks = [], []
    w1s_chunks, w2s_chunks = [], []
    for start in range(0, num_experts, 16):
        cnt = min(16, num_experts - start)
        w1_fp = (
            torch.randn((cnt, 2 * intermediate, hidden), dtype=torch.float16, device="cuda:0")
            * 0.03
        )
        w2_fp = (
            torch.randn((cnt, hidden, intermediate), dtype=torch.float16, device="cuda:0")
            * 0.03
        )
        bank = quantize_experts_to_marlin_u4b8(w1_fp, w2_fp, group_size=group_size)
        w1_chunks.append(bank.w1_q)
        w2_chunks.append(bank.w2_q)
        w1s_chunks.append(bank.w1_s)
        w2s_chunks.append(bank.w2_s)
        del w1_fp, w2_fp, bank

    w1 = torch.cat(w1_chunks, dim=0).contiguous()
    w2 = torch.cat(w2_chunks, dim=0).contiguous()
    w1_s = torch.cat(w1s_chunks, dim=0).contiguous()
    w2_s = torch.cat(w2s_chunks, dim=0).contiguous()
    empty_g = torch.empty((num_experts, 0), dtype=torch.int32, device="cuda:0")

    layer = torch.nn.Module()
    layer.layer_id = layer_id  # type: ignore[assignment]
    if compressed_tensors_layout:
        layer.register_parameter("w13_weight_packed", torch.nn.Parameter(w1, requires_grad=False))
        layer.register_parameter("w2_weight_packed", torch.nn.Parameter(w2, requires_grad=False))
        layer.register_parameter("w13_weight_scale", torch.nn.Parameter(w1_s, requires_grad=False))
        layer.register_parameter("w2_weight_scale", torch.nn.Parameter(w2_s, requires_grad=False))
        layer.register_parameter(
            "w13_weight_g_idx", torch.nn.Parameter(empty_g.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "w2_weight_g_idx", torch.nn.Parameter(empty_g.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "w13_g_idx_sort_indices", torch.nn.Parameter(empty_g.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "w2_g_idx_sort_indices", torch.nn.Parameter(empty_g.clone(), requires_grad=False)
        )
        layer.w13_weight = layer.w13_weight_packed
        layer.w2_weight = layer.w2_weight_packed
    else:
        layer.register_parameter("w13_qweight", torch.nn.Parameter(w1, requires_grad=False))
        layer.register_parameter("w2_qweight", torch.nn.Parameter(w2, requires_grad=False))
        layer.register_parameter("w13_scales", torch.nn.Parameter(w1_s, requires_grad=False))
        layer.register_parameter("w2_scales", torch.nn.Parameter(w2_s, requires_grad=False))
        layer.register_parameter(
            "w13_g_idx", torch.nn.Parameter(empty_g.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "w2_g_idx", torch.nn.Parameter(empty_g.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "w13_g_idx_sort_indices", torch.nn.Parameter(empty_g.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "w2_g_idx_sort_indices", torch.nn.Parameter(empty_g.clone(), requires_grad=False)
        )
        layer.w13_weight = layer.w13_qweight
        layer.w2_weight = layer.w2_qweight

    return layer


def _make_moe_config(
    num_experts: int, hidden: int, intermediate: int, top_k: int
) -> FusedMoEConfig:
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device="cuda:0",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float16,
    )


def test_marlin_hybrid_offload_experts_fused_moe_hook_parity():
    if not _skip_unless_v100(min_gpus=1):
        return
    _ensure_workspace_manager("cuda:0")
    clear_shared_cold_slot_pools()

    H, I, E, top_k, group_size = 5120, 2304, 16, 4, 128

    # Default env (disabled) must remain a no-op
    old_env = os.environ.pop("VLLM_SM70_MARLIN_HYBRID_OFFLOAD_HOT_EXPERTS", None)
    try:
        noop_layer = SimpleNamespace()
        assert maybe_enable_sm70_marlin_hybrid_offload(noop_layer) is None  # type: ignore[arg-type]
    finally:
        if old_env is not None:
            os.environ["VLLM_SM70_MARLIN_HYBRID_OFFLOAD_HOT_EXPERTS"] = old_env

    # Full-VRAM baseline kernel
    ref_layer = _make_mock_marlin_layer(E, H, I, group_size=group_size, layer_id=0, seed=13)
    moe_cfg = _make_moe_config(E, H, I, top_k)
    ref_qcfg = int4_w4a16_moe_quant_config(
        w1_scale=ref_layer.w13_scales,
        w2_scale=ref_layer.w2_scales,
        w1_zp=None,
        w2_zp=None,
        block_shape=[0, group_size],
    )
    ref_kernel = make_wna16_moe_kernel(
        moe_quant_config=ref_qcfg,
        moe_config=moe_cfg,
        experts_cls=MarlinExperts,
        is_k_full=True,
        w13_g_idx=ref_layer.w13_g_idx,
        w2_g_idx=ref_layer.w2_g_idx,
        w13_g_idx_sort_indices=ref_layer.w13_g_idx_sort_indices,
        w2_g_idx_sort_indices=ref_layer.w2_g_idx_sort_indices,
    )
    assert type(ref_kernel.fused_experts) is MarlinExperts

    # Partition two layers with custom non-contiguous hot IDs and verify shared cross-layer pool
    hot_ids = [1, 4, 9, 12]
    layer0 = _make_mock_marlin_layer(E, H, I, group_size=group_size, layer_id=0, seed=13)
    layer1 = _make_mock_marlin_layer(
        E, H, I, group_size=group_size, layer_id=1, seed=13, compressed_tensors_layout=True
    )
    state0 = partition_marlin_moe_layer_for_hybrid_offload(
        layer0,
        num_hot_experts=len(hot_ids),
        num_slots_per_bank=4,
        hot_expert_ids=hot_ids,
        overlapped=True,
        set_weight_aliases=True,
    )
    state1 = partition_marlin_moe_layer_for_hybrid_offload(
        layer1,
        num_hot_experts=len(hot_ids),
        num_slots_per_bank=4,
        hot_expert_ids=hot_ids,
        overlapped=True,
        w13_attr="w13_weight_packed",
        w2_attr="w2_weight_packed",
        w13_scale_attr="w13_weight_scale",
        w2_scale_attr="w2_weight_scale",
        w13_zp_attr=None,
        w2_zp_attr=None,
        w13_bias_attr=None,
        w2_bias_attr=None,
        w13_g_idx_attr="w13_weight_g_idx",
        w2_g_idx_attr="w2_weight_g_idx",
        w13_sort_attr="w13_g_idx_sort_indices",
        w2_sort_attr="w2_g_idx_sort_indices",
    )
    assert state0 is not None and state1 is not None
    assert state0.shared_pool is state1.shared_pool
    assert state0.cold_w1.is_pinned() and state0.cold_w2.is_pinned()
    assert state0.resident_hot_vram_bytes * 4 == state0.original_vram_bytes
    assert int(layer0.w13_qweight.shape[0]) == len(hot_ids)

    off_qcfg0 = int4_w4a16_moe_quant_config(
        w1_scale=layer0.w13_scales,
        w2_scale=layer0.w2_scales,
        w1_zp=None,
        w2_zp=None,
        block_shape=[0, group_size],
    )
    off_kernel0 = make_wna16_moe_kernel(
        moe_quant_config=off_qcfg0,
        moe_config=moe_cfg,
        experts_cls=MarlinExperts,
        is_k_full=True,
        w13_g_idx=layer0.w13_g_idx,
        w2_g_idx=layer0.w2_g_idx,
        w13_g_idx_sort_indices=layer0.w13_g_idx_sort_indices,
        w2_g_idx_sort_indices=layer0.w2_g_idx_sort_indices,
        hybrid_offload_state=state0,
    )
    assert isinstance(off_kernel0.fused_experts, MarlinHybridOffloadExperts)

    off_qcfg1 = int4_w4a16_moe_quant_config(
        w1_scale=layer1.w13_weight_scale,
        w2_scale=layer1.w2_weight_scale,
        w1_zp=None,
        w2_zp=None,
        block_shape=[0, group_size],
    )
    off_kernel1 = make_wna16_moe_kernel(
        moe_quant_config=off_qcfg1,
        moe_config=moe_cfg,
        experts_cls=MarlinExperts,
        is_k_full=True,
        w13_g_idx=layer1.w13_weight_g_idx,
        w2_g_idx=layer1.w2_weight_g_idx,
        w13_g_idx_sort_indices=layer1.w13_g_idx_sort_indices,
        w2_g_idx_sort_indices=layer1.w2_g_idx_sort_indices,
        hybrid_offload_state=state1,
    )
    assert isinstance(off_kernel1.fused_experts, MarlinHybridOffloadExperts)

    T = 96
    x = torch.randn((T, H), dtype=torch.float16, device="cuda:0") * 0.2

    def _run_pair(kernel, layer, w1a, w2a, topk_ids, topk_weights, expert_map=None):
        w1_r, w2_r = (
            (ref_layer.w13_qweight, ref_layer.w2_qweight)
            if layer is ref_layer
            else (w1a, w2a)
        )
        return kernel.apply(
            hidden_states=x,
            w1=w1_r,
            w2=w2_r,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=E if expert_map is None else int(expert_map.numel()),
            expert_map=expert_map,
            apply_router_weight_on_input=False,
        )

    # 1. Mixed hot + cold (both overlapped=True and overlapped=False) & CompressedTensors layout
    ids_mix, w_mix = _sample_zipf_routing(T, E, top_k, seed=55)
    ids_mix = ids_mix.to("cuda:0")
    w_mix = w_mix.to("cuda:0")
    y_ref_mix = _run_pair(
        ref_kernel, ref_layer, ref_layer.w13_qweight, ref_layer.w2_qweight, ids_mix, w_mix
    )
    y_ovlp_mix = _run_pair(
        off_kernel0, layer0, layer0.w13_qweight, layer0.w2_qweight, ids_mix, w_mix
    )
    y_ct_mix = _run_pair(
        off_kernel1, layer1, layer1.w13_weight_packed, layer1.w2_weight_packed, ids_mix, w_mix
    )
    state0.overlapped = False
    y_sync_mix = _run_pair(
        off_kernel0, layer0, layer0.w13_qweight, layer0.w2_qweight, ids_mix, w_mix
    )
    state0.overlapped = True

    err_ovlp = (y_ovlp_mix - y_ref_mix).abs().max().item()
    err_sync = (y_sync_mix - y_ref_mix).abs().max().item()
    err_ct = (y_ct_mix - y_ref_mix).abs().max().item()
    assert err_ovlp < 1e-2 and err_sync < 1e-2 and err_ct < 1e-2, (
        err_ovlp,
        err_sync,
        err_ct,
    )

    # 2. Hot-only fast path
    hot_t = torch.tensor(hot_ids, dtype=torch.int32, device="cuda:0")
    ids_hot = hot_t[torch.randint(0, len(hot_ids), (T, top_k), device="cuda:0")]
    w_hot = torch.full((T, top_k), 1.0 / top_k, dtype=torch.float32, device="cuda:0")
    y_ref_hot = _run_pair(
        ref_kernel, ref_layer, ref_layer.w13_qweight, ref_layer.w2_qweight, ids_hot, w_hot
    )
    y_off_hot = _run_pair(
        off_kernel0, layer0, layer0.w13_qweight, layer0.w2_qweight, ids_hot, w_hot
    )
    err_hot = (y_off_hot - y_ref_hot).abs().max().item()
    assert err_hot < 1e-2, f"Hot fast-path error: {err_hot}"

    # 3. Cold-only path (multiple chunks)
    cold_t = torch.tensor(state0.cold_expert_ids, dtype=torch.int32, device="cuda:0")
    ids_cold = cold_t[torch.randint(0, len(cold_t), (T, top_k), device="cuda:0")]
    y_ref_cold = _run_pair(
        ref_kernel, ref_layer, ref_layer.w13_qweight, ref_layer.w2_qweight, ids_cold, w_hot
    )
    y_off_cold = _run_pair(
        off_kernel0, layer0, layer0.w13_qweight, layer0.w2_qweight, ids_cold, w_hot
    )
    err_cold = (y_off_cold - y_ref_cold).abs().max().item()
    assert err_cold < 1e-2, f"Cold-only error: {err_cold}"

    # 4. EP expert_map path (mixed hot/cold + unmapped -1 experts, plus hot-only EP fast path)
    ep_map = torch.full((2 * E,), -1, dtype=torch.int32, device="cuda:0")
    ep_map[E:] = torch.arange(E, dtype=torch.int32, device="cuda:0")
    ids_ep_mix = ids_mix + E
    ids_ep_mix[: T // 4, :2] = 0  # unmapped global experts (-1 after expert_map)
    y_ref_ep = _run_pair(
        ref_kernel, ref_layer, ref_layer.w13_qweight, ref_layer.w2_qweight, ids_ep_mix, w_mix, ep_map
    )
    y_off_ep = _run_pair(
        off_kernel0, layer0, layer0.w13_qweight, layer0.w2_qweight, ids_ep_mix, w_mix, ep_map
    )
    err_ep = (y_off_ep - y_ref_ep).abs().max().item()
    assert err_ep < 1e-2, f"EP expert_map error: {err_ep}"

    ids_ep_hot = ids_hot + E
    ids_ep_hot[: T // 4, 0] = 0
    y_ref_ep_hot = _run_pair(
        ref_kernel, ref_layer, ref_layer.w13_qweight, ref_layer.w2_qweight, ids_ep_hot, w_hot, ep_map
    )
    y_off_ep_hot = _run_pair(
        off_kernel0, layer0, layer0.w13_qweight, layer0.w2_qweight, ids_ep_hot, w_hot, ep_map
    )
    err_ep_hot = (y_off_ep_hot - y_ref_ep_hot).abs().max().item()
    assert err_ep_hot < 1e-2, f"EP hot fast-path error: {err_ep_hot}"

    print(
        f"PASS FusedMoE MarlinHybridOffloadExperts (E={E}->hot={len(hot_ids)}): "
        f"ovlp_err={err_ovlp:.6f} sync_err={err_sync:.6f} ct_err={err_ct:.6f} "
        f"hot_err={err_hot:.6f} cold_err={err_cold:.6f} ep_err={err_ep:.6f} ep_hot_err={err_ep_hot:.6f}"
    )

    del ref_kernel, off_kernel0, off_kernel1, ref_layer, layer0, layer1, state0, state1
    clear_shared_cold_slot_pools()
    torch.cuda.empty_cache()


def test_quantization_method_hooks_parity():
    if not _skip_unless_v100(min_gpus=1):
        return
    _ensure_workspace_manager("cuda:0")
    clear_shared_cold_slot_pools()

    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        maybe_make_prepare_finalize,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
        FusedMoEKernel,
    )
    from vllm.model_executor.layers.quantization.auto_gptq import (
        AutoGPTQConfig,
        AutoGPTQMoEMethod,
    )
    from vllm.model_executor.layers.quantization.awq_marlin import (
        AWQMarlinConfig,
        AWQMarlinMoEMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16_marlin import (  # noqa: E501
        CompressedTensorsWNA16MarlinMoEMethod,
    )

    E, H, I, top_k, group_size = 8, 5120, 2304, 2, 128
    moe_cfg = _make_moe_config(E, H, I, top_k)

    def _build_raw_layer(method, seed: int) -> torch.nn.Module:
        layer = torch.nn.Module()
        layer.layer_id = 0
        layer.hidden_size = H
        layer.intermediate_size_per_partition = I
        layer.local_num_experts = E
        layer.num_experts = E
        layer.activation = MoEActivation.SILU
        layer.global_num_experts = E
        layer.apply_router_weight_on_input = False
        layer.expert_map = None
        layer._expert_routing_tables = lambda: None
        with torch.device("cuda:0"):
            method.create_weights(layer, E, H, I, torch.float16, intermediate_size_full=I)
        g = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for name, param in layer.named_parameters():
                if "qweight" in name or "weight_packed" in name:
                    param.data.copy_(
                        torch.randint(
                            0, 0x7FFF_FFFF, param.shape, generator=g, dtype=torch.int32
                        ).to("cuda:0")
                    )
                elif "qzeros" in name:
                    if param.dtype in (torch.int32, torch.int64):
                        param.data.fill_(0x44444444)
                    else:
                        param.data.zero_()
                elif "scales" in name or "weight_scale" in name:
                    param.data.copy_(
                        (torch.randn(param.shape, generator=g) * 0.02 + 0.05)
                        .to(param.dtype)
                        .to("cuda:0")
                    )
                elif "g_idx" in name and "sort_indices" not in name and param.numel() > 0:
                    idx = (
                        (torch.arange(param.shape[1], dtype=torch.int32) // group_size)
                        .unsqueeze(0)
                        .expand_as(param)
                    )
                    param.data.copy_(idx.to("cuda:0"))
        return layer

    awq_cfg = AWQMarlinConfig(
        weight_bits=4,
        group_size=group_size,
        zero_point=True,
        lm_head_quantized=False,
        modules_to_not_convert=[],
        full_config={},
    )
    gptq_cfg = AutoGPTQConfig(
        weight_bits=4,
        group_size=group_size,
        desc_act=False,
        is_sym=True,
        lm_head_quantized=False,
        dynamic={},
        full_config={},
    )
    ct_wquant = SimpleNamespace(
        num_bits=4,
        type="int",
        symmetric=True,
        strategy="group",
        group_size=group_size,
        actorder=None,
    )

    x = torch.randn((32, H), dtype=torch.float16, device="cuda:0") * 0.2
    g = torch.Generator(device="cpu").manual_seed(123)
    probs = torch.softmax(torch.randn((32, E), generator=g), dim=-1)
    topk_w, topk_i = torch.topk(probs, k=top_k, dim=-1)
    topk_w = topk_w.to(device="cuda:0", dtype=torch.float32)
    topk_i = topk_i.to(device="cuda:0", dtype=torch.int32)

    env_keys = (
        "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_HOT_EXPERTS",
        "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_SLOTS",
        "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_POLICY",
    )
    saved_env = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["VLLM_SM70_MARLIN_HYBRID_OFFLOAD_HOT_EXPERTS"] = "0"

        awq_off = AWQMarlinMoEMethod(awq_cfg, moe_cfg)
        l_awq0 = _build_raw_layer(awq_off, seed=10)
        awq_off.process_weights_after_loading(l_awq0)
        assert not hasattr(l_awq0, "_sm70_marlin_hybrid_offload")
        assert type(awq_off.moe_kernel.fused_experts) is MarlinExperts

        gptq_off = AutoGPTQMoEMethod(gptq_cfg, moe_cfg)
        l_gptq0 = _build_raw_layer(gptq_off, seed=11)
        gptq_off.process_weights_after_loading(l_gptq0)
        assert not hasattr(l_gptq0, "_sm70_marlin_hybrid_offload")
        assert type(gptq_off.moe_kernel.fused_experts) is MarlinExperts

        ct_off = CompressedTensorsWNA16MarlinMoEMethod(ct_wquant, None, moe_cfg)
        l_ct0 = _build_raw_layer(ct_off, seed=12)
        ct_off.process_weights_after_loading(l_ct0)
        assert not hasattr(l_ct0, "_sm70_marlin_hybrid_offload")
        ct_off.moe_quant_config = ct_off.get_fused_moe_quant_config(l_ct0)
        pf_ct0 = maybe_make_prepare_finalize(
            moe=moe_cfg, quant_config=ct_off.moe_quant_config, allow_new_interface=True
        )
        ct_exp0 = ct_off.select_gemm_impl(pf_ct0, l_ct0)
        assert type(ct_exp0) is MarlinExperts
        ct_k0 = FusedMoEKernel(pf_ct0, ct_exp0)

        with torch.no_grad():
            y_awq_ref = awq_off.apply(l_awq0, x, topk_w, topk_i, None, None)
            y_gptq_ref = gptq_off.apply(l_gptq0, x, topk_w, topk_i, None, None)
            y_ct_ref = ct_k0.apply(
                x, l_ct0.w13_weight, l_ct0.w2_weight, topk_w, topk_i, MoEActivation.SILU, E, None, False
            )

        clear_shared_cold_slot_pools()
        os.environ["VLLM_SM70_MARLIN_HYBRID_OFFLOAD_HOT_EXPERTS"] = "4"
        os.environ["VLLM_SM70_MARLIN_HYBRID_OFFLOAD_SLOTS"] = "4"
        os.environ["VLLM_SM70_MARLIN_HYBRID_OFFLOAD_POLICY"] = "first"

        awq_on = AWQMarlinMoEMethod(awq_cfg, moe_cfg)
        l_awq1 = _build_raw_layer(awq_on, seed=10)
        awq_on.process_weights_after_loading(l_awq1)
        assert hasattr(l_awq1, "_sm70_marlin_hybrid_offload")
        assert type(awq_on.moe_kernel.fused_experts) is MarlinHybridOffloadExperts
        assert int(l_awq1.w13_qweight.shape[0]) == 4 and int(l_awq1.w13_weight.shape[0]) == 4

        gptq_on = AutoGPTQMoEMethod(gptq_cfg, moe_cfg)
        l_gptq1 = _build_raw_layer(gptq_on, seed=11)
        gptq_on.process_weights_after_loading(l_gptq1)
        assert hasattr(l_gptq1, "_sm70_marlin_hybrid_offload")
        assert l_gptq1._sm70_marlin_hybrid_offload.cold_w1_zp is None
        assert type(gptq_on.moe_kernel.fused_experts) is MarlinHybridOffloadExperts
        assert int(l_gptq1.w13_qweight.shape[0]) == 4

        ct_on = CompressedTensorsWNA16MarlinMoEMethod(ct_wquant, None, moe_cfg)
        l_ct1 = _build_raw_layer(ct_on, seed=12)
        ct_on.process_weights_after_loading(l_ct1)
        assert hasattr(l_ct1, "_sm70_marlin_hybrid_offload")
        ct_on.moe_quant_config = ct_on.get_fused_moe_quant_config(l_ct1)
        pf_ct1 = maybe_make_prepare_finalize(
            moe=moe_cfg, quant_config=ct_on.moe_quant_config, allow_new_interface=True
        )
        ct_exp1 = ct_on.select_gemm_impl(pf_ct1, l_ct1)
        assert type(ct_exp1) is MarlinHybridOffloadExperts
        assert int(l_ct1.w13_weight_packed.shape[0]) == 4
        ct_k1 = FusedMoEKernel(pf_ct1, ct_exp1)

        class _BatchedPF:
            activation_format = FusedMoEActivationFormat.BatchedExperts

        try:
            ct_on.select_gemm_impl(_BatchedPF(), l_ct1)
            raise AssertionError("Expected NotImplementedError for BatchedExperts")
        except NotImplementedError:
            pass

        with torch.no_grad():
            y_awq_on = awq_on.apply(l_awq1, x, topk_w, topk_i, None, None)
            y_gptq_on = gptq_on.apply(l_gptq1, x, topk_w, topk_i, None, None)
            y_ct_on = ct_k1.apply(
                x, l_ct1.w13_weight, l_ct1.w2_weight, topk_w, topk_i, MoEActivation.SILU, E, None, False
            )

        awq_err = (y_awq_on - y_awq_ref).abs().max().item()
        gptq_err = (y_gptq_on - y_gptq_ref).abs().max().item()
        ct_err = (y_ct_on - y_ct_ref).abs().max().item()
        assert awq_err < 1e-2 and gptq_err < 1e-2 and ct_err < 1e-2, (
            awq_err,
            gptq_err,
            ct_err,
        )
        print(
            f"PASS QuantMethod Hooks (AWQ/AutoGPTQ-sym/CompressedTensors): "
            f"awq_err={awq_err:.6f} gptq_err={gptq_err:.6f} ct_err={ct_err:.6f}"
        )
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        clear_shared_cold_slot_pools()
        torch.cuda.empty_cache()


def test_sm70_marlin_hybrid_offload_parity():
    if not _skip_unless_v100(min_gpus=2):
        return
    eng = HybridV100OffloadEngine(
        hidden=5120,
        intermediate=2304,
        num_hot_experts=8,
        num_cold_experts=16,
        num_slots_per_bank=4,
        group_size=128,
        keep_vram_ref=True,
    )
    T, top_k = 128, 4
    x0 = torch.randn((T, 5120), dtype=torch.float16, device="cuda:0") * 0.2
    ids0, w0 = _sample_zipf_routing(T, 24, top_k, seed=99)
    ids0 = ids0.to("cuda:0")
    w0 = w0.to("cuda:0")

    y_ref = eng.forward_full_vram_reference(x0, ids0, w0)
    y_sync = eng.forward(x0, ids0, w0, layer_id=0, overlapped=False)
    y_ovlp = eng.forward(x0, ids0, w0, layer_id=1, overlapped=True)

    sync_err = (y_sync - y_ref).abs().max().item()
    ovlp_err = (y_ovlp - y_ref).abs().max().item()
    assert sync_err < 1e-2 and ovlp_err < 1e-2, f"Parity failed: sync={sync_err}, ovlp={ovlp_err}"
    print(
        f"PASS HybridV100OffloadEngine (H=5120, I=2304): sync_err={sync_err:.6f} ovlp_err={ovlp_err:.6f}"
    )
    del eng
    torch.cuda.empty_cache()


def _bench_ms(fn, warmup: int = 2, iters: int = 6, sync_all: bool = True) -> float:
    for _ in range(warmup):
        fn()
    if sync_all and torch.cuda.device_count() > 1:
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
    else:
        torch.cuda.synchronize(0)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if sync_all and torch.cuda.device_count() > 1:
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
    else:
        torch.cuda.synchronize(0)
    return (time.perf_counter() - t0) / iters * 1000.0


def run_ab_benchmark() -> None:
    _ensure_workspace_manager("cuda:0")
    clear_shared_cold_slot_pools()
    H, I, E, top_k, num_hot, slots = 5120, 2304, 384, 6, 96, 8

    # 1. Single-GPU FusedMoEKernel hook A/B (384 experts partitioned into 96 HBM2 + 288 pinned RAM)
    layer = _make_mock_marlin_layer(E, H, I, group_size=128, layer_id=0, seed=42)
    state = partition_marlin_moe_layer_for_hybrid_offload(
        layer,
        num_hot_experts=num_hot,
        num_slots_per_bank=slots,
        policy="first",
        overlapped=True,
        set_weight_aliases=True,
    )
    assert state is not None
    moe_cfg = _make_moe_config(E, H, I, top_k)
    qcfg = int4_w4a16_moe_quant_config(
        w1_scale=layer.w13_scales,
        w2_scale=layer.w2_scales,
        w1_zp=None,
        w2_zp=None,
        block_shape=[0, 128],
    )
    kernel = make_wna16_moe_kernel(
        moe_quant_config=qcfg,
        moe_config=moe_cfg,
        experts_cls=MarlinExperts,
        is_k_full=True,
        w13_g_idx=layer.w13_g_idx,
        w2_g_idx=layer.w2_g_idx,
        w13_g_idx_sort_indices=layer.w13_g_idx_sort_indices,
        w2_g_idx_sort_indices=layer.w2_g_idx_sort_indices,
        hybrid_offload_state=state,
    )
    mib = 1024 * 1024
    print(
        f"FusedMoEKernel Footprint (E={E}, H={H}, I={I}): "
        f"Un-offloaded={state.original_vram_bytes/mib:.1f} MiB -> "
        f"Hot HBM2={state.resident_hot_vram_bytes/mib:.1f} MiB + "
        f"Cold Pinned RAM={state.pinned_cold_ram_bytes/mib:.1f} MiB + "
        f"SharedPool={state.shared_pool.memory_footprint_bytes()/mib:.1f} MiB"
    )
    for regime, T in [("Decode_T1", 1), ("Decode_T16", 16), ("Prefill_T256", 256), ("Prefill_T1024", 1024)]:
        x = torch.randn((T, H), dtype=torch.float16, device="cuda:0") * 0.2
        ids, w = _sample_zipf_routing(T, E, top_k, seed=77 + T)
        ids = ids.to("cuda:0")
        w = w.to("cuda:0")
        hits = int((ids < num_hot).sum().item())
        tot = int(ids.numel())
        uniq_c = int(torch.unique(ids[ids >= num_hot]).numel())

        def _call(ovlp: bool):
            state.overlapped = ovlp
            return kernel.apply(
                hidden_states=x,
                w1=layer.w13_qweight,
                w2=layer.w2_qweight,
                topk_weights=w,
                topk_ids=ids,
                activation=MoEActivation.SILU,
                global_num_experts=E,
                expert_map=None,
                apply_router_weight_on_input=False,
            )

        sync_ms = _bench_ms(lambda: _call(False), sync_all=False)
        ovlp_ms = _bench_ms(lambda: _call(True), sync_all=False)
        print(
            f"[FusedMoE {regime:14s}] hot={hits:4d}/{tot:4d} ({hits/tot:5.1%}) uniq_cold={uniq_c:3d} | "
            f"Sync={sync_ms:7.2f}ms | AsyncOverlap={ovlp_ms:7.2f}ms ({sync_ms/ovlp_ms:.2f}x)"
        )

    del kernel, layer, state
    clear_shared_cold_slot_pools()
    torch.cuda.empty_cache()

    if torch.cuda.device_count() < 2:
        return

    # 2. 2-GPU HybridV100OffloadEngine (TP=2 hot + cold pinned RAM)
    eng = HybridV100OffloadEngine(
        hidden=H,
        intermediate=I,
        num_hot_experts=num_hot,
        num_cold_experts=E - num_hot,
        num_slots_per_bank=slots,
        group_size=128,
        keep_vram_ref=False,
    )
    hot_mb = (eng.hot_tp_banks[0].bytes_per_expert * num_hot) / mib
    cold_mb = (
        eng.cold_host_w1_q.nbytes
        + eng.cold_host_w1_s.nbytes
        + eng.cold_host_w2_q.nbytes
        + eng.cold_host_w2_s.nbytes
    ) / mib
    pool_mb = eng.cold_pool.memory_footprint_bytes() / mib
    print(
        f"2-GPU Engine Footprint (384 exp): Hot-TP={hot_mb:.1f} MiB/GPU | Cold Pinned RAM={cold_mb:.1f} MiB | SharedPool={pool_mb:.1f} MiB"
    )

    for regime, T in [("Decode_T1", 1), ("Decode_T16", 16), ("Prefill_T256", 256), ("Prefill_T1024", 1024)]:
        x0 = torch.randn((T, H), dtype=torch.float16, device="cuda:0") * 0.2
        ids0, w0 = _sample_zipf_routing(T, E, top_k, seed=77 + T)
        ids0 = ids0.to("cuda:0")
        w0 = w0.to("cuda:0")
        hits = int((ids0 < num_hot).sum().item())
        tot = int(ids0.numel())
        uniq_c = int(torch.unique(ids0[ids0 >= num_hot]).numel())
        sync_ms = _bench_ms(lambda: eng.forward(x0, ids0, w0, layer_id=0, overlapped=False))
        ovlp_ms = _bench_ms(lambda: eng.forward(x0, ids0, w0, layer_id=1, overlapped=True))
        print(
            f"[TP2+Cold {regime:14s}] hot={hits:4d}/{tot:4d} ({hits/tot:5.1%}) uniq_cold={uniq_c:3d} | "
            f"Sync={sync_ms:7.2f}ms | AsyncOverlap={ovlp_ms:7.2f}ms ({sync_ms/ovlp_ms:.2f}x)"
        )


def test_sm70_copy_engine_gate_and_v2_lfu_parity() -> None:
    """Verify starvation-bounded Sm70CopyEngineGate + persistent HBM2 LFU D2D parity."""
    import threading

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
        int4_w4a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
    from vllm.model_executor.layers.fused_moe.experts.sm70_marlin_hybrid_offload import (
        MarlinHybridOffloadExperts,
        Sm70CopyEngineGate,
        clear_shared_cold_slot_pools,
        get_sm70_marlin_hybrid_offload_config,
        partition_marlin_moe_layer_for_hybrid_offload,
        quantize_experts_to_marlin_u4b8,
    )
    from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import make_wna16_moe_kernel
    from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized

    # 1. Multi-thread CopyEngineGate starvation bound (4 peer threads x 2 offload threads)
    gate = Sm70CopyEngineGate(max_peer_streak=4, timeout_secs=5.0)
    errors: list[str] = []

    def _peer_worker() -> None:
        for _ in range(25):
            with gate.acquire_peer_graph():
                time.sleep(0.0005)

    def _offload_worker() -> None:
        for _ in range(12):
            with gate.acquire_offload_batch():
                time.sleep(0.0008)

    threads = [threading.Thread(target=_peer_worker) for _ in range(4)] + [
        threading.Thread(target=_offload_worker) for _ in range(2)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=15.0)
        if th.is_alive():
            errors.append("thread hung")
    assert not errors, f"Sm70CopyEngineGate stress failed: {errors}"
    st_gate = gate.stats()
    assert st_gate["peer_acquisitions"] == 100
    assert st_gate["offload_acquisitions"] == 24
    assert st_gate["max_observed_peer_streak"] <= 4

    # 2. Config env parsing check (defaults stay v1-compatible)
    cfg_default = get_sm70_marlin_hybrid_offload_config()
    assert cfg_default.num_lfu_slots >= 0

    if not torch.cuda.is_available():
        return

    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda:0"))
    clear_shared_cold_slot_pools()

    E, H, I, top_k, group_size = 16, 5120, 2304, 4, 128
    moe_cfg = FusedMoEConfig(
        num_experts=E,
        experts_per_token=top_k,
        hidden_dim=H,
        intermediate_size_per_partition=I,
        num_local_experts=E,
        num_logical_experts=E,
        activation=MoEActivation.SILU,
        device="cuda:0",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float16,
    )
    gen = torch.Generator(device="cuda:0").manual_seed(901)
    w1_fp16 = torch.randn((E, 2 * I, H), dtype=torch.float16, device="cuda:0", generator=gen) * 0.04
    w2_fp16 = torch.randn((E, H, I), dtype=torch.float16, device="cuda:0", generator=gen) * 0.04
    bank = quantize_experts_to_marlin_u4b8(w1_fp16, w2_fp16, group_size=group_size)
    del w1_fp16, w2_fp16

    def _mk_layer() -> torch.nn.Module:
        empty_g = torch.empty((E, 0), dtype=torch.int32, device="cuda:0")
        layer = torch.nn.Module()
        layer.layer_id = 0
        layer.register_parameter("w13_qweight", torch.nn.Parameter(bank.w1_q.clone(), requires_grad=False))
        layer.register_parameter("w2_qweight", torch.nn.Parameter(bank.w2_q.clone(), requires_grad=False))
        layer.register_parameter("w13_scales", torch.nn.Parameter(bank.w1_s.clone(), requires_grad=False))
        layer.register_parameter("w2_scales", torch.nn.Parameter(bank.w2_s.clone(), requires_grad=False))
        layer.register_parameter("w13_g_idx", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        layer.register_parameter("w2_g_idx", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        layer.register_parameter("w13_g_idx_sort_indices", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        layer.register_parameter("w2_g_idx_sort_indices", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        return layer

    ref_layer = _mk_layer()
    ref_qcfg = int4_w4a16_moe_quant_config(
        w1_scale=ref_layer.w13_scales,
        w2_scale=ref_layer.w2_scales,
        w1_zp=None,
        w2_zp=None,
        block_shape=[0, group_size],
    )
    ref_kernel = make_wna16_moe_kernel(
        moe_quant_config=ref_qcfg,
        moe_config=moe_cfg,
        experts_cls=MarlinExperts,
        is_k_full=True,
        w13_g_idx=ref_layer.w13_g_idx,
        w2_g_idx=ref_layer.w2_g_idx,
        w13_g_idx_sort_indices=ref_layer.w13_g_idx_sort_indices,
        w2_g_idx_sort_indices=ref_layer.w2_g_idx_sort_indices,
    )

    off_layer = _mk_layer()
    state = partition_marlin_moe_layer_for_hybrid_offload(
        off_layer,
        num_hot_experts=4,
        num_slots_per_bank=4,
        policy="first",
        overlapped=True,
        set_weight_aliases=True,
        num_lfu_slots=4,
        lfu_promote_budget=4,
        lfu_min_hits=1.0,
        enable_copy_gate=True,
        copy_gate=gate,
        enable_ptr_table=True,
    )
    assert state is not None and state.lfu_cache is not None and state.copy_gate is gate
    off_qcfg = int4_w4a16_moe_quant_config(
        w1_scale=off_layer.w13_scales,
        w2_scale=off_layer.w2_scales,
        w1_zp=None,
        w2_zp=None,
        block_shape=[0, group_size],
    )
    off_kernel = make_wna16_moe_kernel(
        moe_quant_config=off_qcfg,
        moe_config=moe_cfg,
        experts_cls=MarlinExperts,
        is_k_full=True,
        w13_g_idx=off_layer.w13_g_idx,
        w2_g_idx=off_layer.w2_g_idx,
        w13_g_idx_sort_indices=off_layer.w13_g_idx_sort_indices,
        w2_g_idx_sort_indices=off_layer.w2_g_idx_sort_indices,
        hybrid_offload_state=state,
    )
    assert isinstance(off_kernel.fused_experts, MarlinHybridOffloadExperts)

    # 8 steps: steps 0..5 hit cold [4,5,6,7] repeatedly (D2D promoted on step 0, served from HBM2 on 1..5);
    # steps 6..7 test 100%-LFU-hit zero-PCIe fast path (miss_idx == 0) + eviction safety!
    max_err = 0.0
    for step in range(8):
        x = torch.randn((32, H), dtype=torch.float16, device="cuda:0") * 0.2
        if step >= 6:
            ids = torch.tensor(
                [[0, 1, 4, 5] if (t % 2 == 0) else [2, 3, 6, 7] for t in range(32)],
                dtype=torch.int32,
                device="cuda:0",
            )
        else:
            ids = torch.tensor(
                [[0, 1, 4, 5] if (t % 2 == 0) else [2, 6, 7, 8 + (step % 4)] for t in range(32)],
                dtype=torch.int32,
                device="cuda:0",
            )
        w = torch.full((32, top_k), 0.25, dtype=torch.float32, device="cuda:0")
        y_ref = ref_kernel.apply(
            hidden_states=x,
            w1=ref_layer.w13_qweight,
            w2=ref_layer.w2_qweight,
            topk_weights=w,
            topk_ids=ids,
            activation=MoEActivation.SILU,
            global_num_experts=E,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        y_v2 = off_kernel.apply(
            hidden_states=x,
            w1=off_layer.w13_qweight,
            w2=off_layer.w2_qweight,
            topk_weights=w,
            topk_ids=ids,
            activation=MoEActivation.SILU,
            global_num_experts=E,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        err = (y_v2 - y_ref).abs().max().item()
        max_err = max(max_err, err)
        assert err < 1e-2, f"v2 LFU step {step} parity error {err}"
        state.lfu_cache.check_invariants()

    lfu = state.lfu_cache
    assert lfu.d2d_promotions >= 4, f"Expected >=4 zero-PCIe D2D promotions, got {lfu.d2d_promotions}"
    assert lfu.pcie_copies_saved >= 24, f"Expected >=24 PCIe copies saved, got {lfu.pcie_copies_saved}"

    # If optional 1-CTA Sm70ExpertPtrTable native library is loaded, verify 0 GPU table errors!
    ptr_verified = "n/a"
    if lfu.ptr_table is not None and lfu.ptr_table.native is not None:
        err_dev = torch.zeros((1,), dtype=torch.int32, device="cuda:0")
        lfu.ptr_table.native.verify_expert_ptr_table(
            lfu.ptr_table.table.data_ptr(),
            lfu.ptr_table.hbm_mask.data_ptr(),
            E,
            lfu.ptr_table.mask_words,
            err_dev.data_ptr(),
        )
        torch.cuda.synchronize()
        assert int(err_dev.item()) == 0
        ptr_verified = "1-CTA_GPU_OK"

    print(
        f"PASS v2 LFU+D2D+CopyGate FusedMoE Parity: max_err={max_err:.6f}, "
        f"hit_rate={lfu.hit_rate:.1%}, pcie_saved={lfu.pcie_copies_saved}, "
        f"d2d_promotes={lfu.d2d_promotions}, ptr_table={ptr_verified}"
    )
    clear_shared_cold_slot_pools()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    test_marlin_hybrid_offload_experts_fused_moe_hook_parity()
    test_quantization_method_hooks_parity()
    test_sm70_marlin_hybrid_offload_parity()
    test_sm70_copy_engine_gate_and_v2_lfu_parity()
    if args.bench:
        run_ab_benchmark()
