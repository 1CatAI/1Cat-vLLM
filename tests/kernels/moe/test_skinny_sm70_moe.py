# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Skinny QPN MoE (moe_backend="sm70_skinny") for NVFP4 and MXFP4."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vllm import _custom_ops as custom_ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import (
    skinny_sm70_moe as skinny_moe_module,
)
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    Mxfp4SkinnySm70Experts,
    Nvfp4SkinnySm70Experts,
    QpnFragmentOrder,
    _fragment_tables,
    _ScaleCaches,
    grouped_splitk,
    nvfp4_skinny_scale_reason,
    qpn_fragment_order,
    qpn_prepack,
    qpn_scale_entries,
    rebase_e8m0_for_fp16,
    skinny_w1_splitk,
    skinny_w2_splitk,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    _get_priority_backends,
    map_mxfp4_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    map_nvfp4_backend,
)
from vllm.model_executor.layers.fused_moe.sm70.reduction import weighted_reduce_rows
from vllm.model_executor.layers.fused_moe.sm70.routing import group_routing_reference
from vllm.model_executor.layers.quantization.utils.csf32_expand import (
    CsfExpertScales,
)
from vllm.model_executor.layers.quantization.utils.csf32_scales import encode_csf32
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    break_fp4_bytes,
)
from vllm.model_executor.layers.quantization.utils.s5_scales import (
    PackedScales,
    encode_scales,
)
from vllm.platforms import current_platform


def _pow2(e8m0: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, e8m0.to(torch.float64) - 127)


# ---------------------------------------------------------------------------
# Host-side preparation
# ---------------------------------------------------------------------------


def test_rebase_reproduces_every_scale_exactly():
    generator = torch.Generator().manual_seed(0)
    low = torch.randint(95, 108, (4, 1, 1), generator=generator)
    offsets = torch.randint(0, 20, (4, 8, 6), generator=generator)
    scales = (low + offsets).to(torch.uint8)

    rebased = scales.clone()
    global_scale = rebase_e8m0_for_fp16(rebased)

    assert int(rebased.min()) >= 113 and int(rebased.max()) <= 142
    restored = _pow2(rebased) * global_scale.to(torch.float64).view(-1, 1, 1)
    assert torch.equal(restored, _pow2(scales))


def test_rebase_dry_run_preserves_checkpoint_bytes():
    scales = torch.tensor([[[100, 110, 119]]], dtype=torch.uint8)
    before = scales.clone()
    expected = rebase_e8m0_for_fp16(scales, dry_run=True)
    assert torch.equal(scales, before)
    assert torch.equal(rebase_e8m0_for_fp16(scales), expected)


def test_scale_conversion_checks_both_projections_before_mutating():
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        convert_weight_to_mxfp4_moe_kernel_format,
    )

    layer = nn.Module()
    s13 = torch.full((1, 32, 8), 100, dtype=torch.uint8)
    s2 = torch.full((1, 32, 8), 255, dtype=torch.uint8)
    before = s13.clone()
    with pytest.raises(ValueError, match="NaN"):
        convert_weight_to_mxfp4_moe_kernel_format(
            Mxfp4MoeBackend.SM70_SKINNY,
            layer,
            torch.zeros(1, 32, 128, dtype=torch.uint8),
            torch.zeros(1, 32, 128, dtype=torch.uint8),
            s13,
            s2,
        )
    assert torch.equal(s13, before)
    assert not list(layer.parameters())


def test_rebase_keeps_the_global_scale_inside_fp16():
    # All scales high: lifting the smallest to 113 would need a negative
    # shift whose global scale times 2^14 overflows fp16.
    scales = torch.full((1, 4, 4), 124, dtype=torch.uint8)
    scales[0, 0, 0] = 128

    rebased = scales.clone()
    global_scale = rebase_e8m0_for_fp16(rebased)

    assert float(global_scale) * 2**14 <= 2**15
    restored = _pow2(rebased) * float(global_scale)
    assert torch.equal(restored, _pow2(scales))


@pytest.mark.parametrize(
    ("low", "high", "message"),
    [
        (100, 255, "NaN"),
        (95, 125, "span"),
        (80, 90, "outside"),
    ],
)
def test_rebase_refuses_scales_the_kernels_cannot_represent(low, high, message):
    scales = torch.full((1, 2, 2), low, dtype=torch.uint8)
    scales[0, 1, 1] = high

    untouched = scales.clone()

    with pytest.raises(ValueError, match=message):
        rebase_e8m0_for_fp16(scales)
    assert torch.equal(scales, untouched)


def _experts_with_rasters(cls, w1_scales, w2_scales):
    experts = cls.__new__(cls)
    experts._w1_block_scales = w1_scales
    experts._w2_block_scales = w2_scales
    return experts


def test_nvfp4_rasters_keep_16_or_fold_to_32():
    # fp8-e4m3 bytes with zero mantissa are powers of two; duplicated pairs
    # are an MXFP4 raster in NVFP4 form.
    duplicated = torch.tensor([[[0x38, 0x38, 0x40, 0x40]]], dtype=torch.uint8)
    distinct = torch.tensor([[[0x38, 0x40, 0x40, 0x48]]], dtype=torch.uint8)
    layer = nn.Module()

    kept = _experts_with_rasters(Nvfp4SkinnySm70Experts, distinct, distinct.clone())
    folded = _experts_with_rasters(
        Nvfp4SkinnySm70Experts, duplicated, duplicated.clone()
    )

    assert kept._scale_rasters(layer)[2] == 16
    s13, _, group = folded._scale_rasters(layer)
    assert group == 32
    assert s13.tolist() == [[[0x38 // 8 + 120, 0x40 // 8 + 120]]]


def test_mxfp4_rasters_pass_through_at_32():
    scales = torch.full((2, 4, 2), 120, dtype=torch.uint8)
    experts = _experts_with_rasters(Mxfp4SkinnySm70Experts, scales, scales.clone())

    s13, s2, group = experts._scale_rasters(nn.Module())

    assert group == 32
    assert s13 is not None and torch.equal(s13, scales)
    assert torch.equal(s2, scales)


def test_zero_nvfp4_scales_are_not_folded_into_nonzero_mxfp4():
    scales = torch.tensor([[[0, 0, 0x38, 0x38]]], dtype=torch.uint8)
    experts = _experts_with_rasters(Nvfp4SkinnySm70Experts, scales, scales.clone())
    s13, s2, group = experts._scale_rasters(nn.Module())
    assert group == 16
    assert torch.equal(s13, scales) and torch.equal(s2, scales)


@pytest.mark.parametrize("value", [0.0, 0.001, 0.37, 3.99])
def test_nvfp4_global_scales_admit_finite_rebias(value):
    scales = torch.full((4,), value)
    assert nvfp4_skinny_scale_reason(scales, scales) is None


@pytest.mark.parametrize("value", [4.0, 100.0, float("inf"), float("nan"), -1.0])
def test_nvfp4_global_scales_reject_invalid_or_overflowing_rebias(value):
    scales = torch.full((4,), value)
    assert nvfp4_skinny_scale_reason(scales, scales) is not None


def test_nvfp4_gate_and_up_require_the_same_global_factor():
    g1 = torch.tensor([[0.25, 0.5], [0.5, 0.5]])
    assert "shared factor" in nvfp4_skinny_scale_reason(g1, torch.ones(2))


@pytest.mark.parametrize("order", list(QpnFragmentOrder))
@pytest.mark.parametrize("scale_group", [16, 32])
def test_qpn_prepack_only_permutes_the_checkpoint_bytes(scale_group, order):
    generator = torch.Generator().manual_seed(2)
    codes = torch.randint(0, 256, (64, 128), generator=generator).to(torch.uint8)
    scales = torch.randint(0, 256, (64, 256 // scale_group), generator=generator).to(
        torch.uint8
    )

    qc, qs = qpn_prepack(codes, scales, scale_group, order)

    nibbles = torch.cat([codes & 0xF, codes >> 4]).flatten()
    packed_nibbles = torch.cat([qc & 0xF, qc >> 4])
    assert torch.equal(torch.sort(packed_nibbles).values, torch.sort(nibbles).values)
    assert torch.equal(torch.sort(qs).values, torch.sort(scales.flatten()).values)


@pytest.mark.parametrize("order", list(QpnFragmentOrder))
def test_fragment_tables_place_every_code_and_scale_once(order):
    code_col, code_k, scale_col = _fragment_tables(order, torch.device("cpu"))
    positions = (code_col * 16 + code_k).flatten()
    assert torch.equal(torch.sort(positions).values, torch.arange(512))
    assert torch.equal(torch.sort(scale_col).values, torch.arange(32))


def test_m16n8k8_scale_bytes_follow_their_lanes_columns():
    # A lane reads the four scale bytes of its row group, which must belong to
    # the columns its code words hold.
    code_col, _, scale_col = _fragment_tables(
        QpnFragmentOrder.M16N8K8, torch.device("cpu")
    )
    for lane in range(32):
        row_group = scale_col[(lane >> 2) * 4 : (lane >> 2) * 4 + 4]
        assert set(code_col[lane].tolist()) == set(row_group.tolist())


@pytest.mark.parametrize("order", list(QpnFragmentOrder), ids=lambda o: o.name.lower())
def test_vec4_w13_layout_is_packed_for_m8n8k4_only(monkeypatch, order):
    # The vec4 w13 layout (scale mode 3) is read by the m8n8k4 fused w13+SiLU
    # and prefill kernels only; m16n8k8 weights keep the plain fragment order.
    for name in ("skinny_moe_qpn_w13_silu_sm70", "skinny_moe_qpn_prefill_sm70"):
        monkeypatch.setattr(torch.ops._C, name, object(), raising=False)
    generator = torch.Generator().manual_seed(5)
    num_experts = 2
    w13, s13, w2, s2, _, _ = _nvfp4_moe(generator, num_experts, 128, 64)
    experts = _experts_with_rasters(Nvfp4SkinnySm70Experts, s13.clone(), s2.clone())
    experts._fragment_order = order
    experts._csf_planes = None
    layer = SimpleNamespace(
        w13_weight=SimpleNamespace(data=w13.clone()),
        w2_weight=SimpleNamespace(data=w2.clone()),
    )
    experts.process_weights_after_loading(layer)
    plain = torch.stack(
        [qpn_prepack(w13[e], s13[e], 16, order)[0] for e in range(num_experts)]
    )
    vec4 = order == QpnFragmentOrder.M8N8K4
    assert experts._w13_scale_mode == (3 if vec4 else 0)
    assert torch.equal(layer.w13_weight.data.view(num_experts, -1), plain) != vec4


def test_qpn_prepack_refuses_shapes_the_kernels_do_not_tile():
    with pytest.raises(ValueError, match="N % 32"):
        qpn_prepack(
            torch.zeros(48, 64, dtype=torch.uint8),
            torch.zeros(48, 8, dtype=torch.uint8),
            16,
            QpnFragmentOrder.M8N8K4,
        )


def test_backend_is_registered_for_automatic_selection():
    assert map_nvfp4_backend("sm70_skinny") == NvFp4MoeBackend.SM70_SKINNY
    assert map_mxfp4_backend("sm70_skinny") == [Mxfp4MoeBackend.SM70_SKINNY]
    assert Mxfp4MoeBackend.SM70_SKINNY in _get_priority_backends()


@pytest.mark.parametrize("order", list(QpnFragmentOrder))
@pytest.mark.parametrize("k", [128, 256, 320, 512, 640, 1024, 2048, 4096, 5120])
def test_grouped_launch_uses_actual_alignment(k, order):
    split = grouped_splitk(k, order)
    assert (k // 16) % split == 0


def test_m16n8k8_split_keeps_sixteen_groups_per_warp_where_it_can():
    order = QpnFragmentOrder.M16N8K8
    assert grouped_splitk(4096, order) == 8
    assert grouped_splitk(2048, order) == 8
    assert grouped_splitk(640, order) == 4
    assert grouped_splitk(320, order) == 4


def test_m8n8k4_split_prefers_eight_warps():
    order = QpnFragmentOrder.M8N8K4
    assert grouped_splitk(4096, order) == 8
    assert grouped_splitk(2048, order) == 8
    assert grouped_splitk(640, order) == 8
    # K/16 = 20: 8 does not divide, 16 neither, 10 does
    assert grouped_splitk(320, order) == 10


# Main's tuned split-K for the Qwen4 shape (hidden 2048, intermediate 128) on
# Volta, per num_tokens 1..69, read off 1Cat main 40acfd46ba.
_MAIN_W1_SPLITK = {
    0: [16] * 5 + [8] * 7 + [4] * 16 + [8] * 41,
    1: [16] * 5 + [8] * 7 + [4] * 16 + [8] * 41,
    2: [8] * 69,
}


@pytest.mark.parametrize("scale_mode", sorted(_MAIN_W1_SPLITK))
def test_volta_qwen4_split_k_is_mains_table(monkeypatch, scale_mode):
    # The fragment order extends the choice to other cards and shapes; it must
    # not move main's tuned m8n8k4 values, including the tokens its table
    # leaves to the default.
    monkeypatch.delenv("VLLM_SM70_SKINNY_W1_SPLITK", raising=False)
    monkeypatch.delenv("VLLM_SM70_SKINNY_W2_SPLITK", raising=False)
    order = QpnFragmentOrder.M8N8K4
    tokens = range(1, 70)
    w1 = [skinny_w1_splitk(t, 2048, order, scale_mode) for t in tokens]
    w2 = [skinny_w2_splitk(t, 128, order) for t in tokens]
    assert w1 == _MAIN_W1_SPLITK[scale_mode]
    assert w2 == [1] * len(tokens)


@pytest.mark.parametrize(
    "order,k",
    [(order, k) for order in QpnFragmentOrder for k in (0, 319)]
    # Volta's 8, 10 and 16 warps cannot split 4 or 12 groups; Turing's 4 can.
    + [(QpnFragmentOrder.M8N8K4, 64), (QpnFragmentOrder.M8N8K4, 192)],
)
def test_grouped_launch_rejects_unsupported_alignment(k, order):
    with pytest.raises(ValueError):
        grouped_splitk(k, order)


@pytest.mark.parametrize("scale_mode", [0, 1])
def test_large_batches_keep_the_scale_format_and_device_routing(scale_mode):
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts._scale_mode = scale_mode
    calls = []

    def grouped(output, hidden_states, *args):
        calls.append((hidden_states.shape[0], experts._scale_mode))
        output.copy_(hidden_states)

    experts._apply_grouped = grouped
    x = torch.arange(513 * 128, dtype=torch.float32).reshape(513, 128)
    out = torch.empty_like(x)
    experts.apply(
        out,
        x,
        torch.empty(4, 256, 64),
        torch.empty(4, 128, 64),
        torch.ones(513, 128),
        torch.zeros(513, 128, dtype=torch.int64),
        MoEActivation.SILU,
        4,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
    )
    assert torch.equal(out, x)
    assert len(calls) > 1
    assert sum(rows for rows, _ in calls) == 513
    assert all(rows * 128 <= 65535 and mode == scale_mode for rows, mode in calls)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({}, None),
        ({"hidden_dim": 320, "intermediate_size_per_partition": 640}, None),
        # Not a multiple of 64: no fragment order can tile these.
        ({"hidden_dim": 160}, "hidden dimension"),
        ({"intermediate_size_per_partition": 96}, "intermediate dimension"),
        ({"in_dtype": torch.bfloat16}, "FP16"),
        ({"has_bias": True}, "expert bias"),
        ({"swiglu_limit": 7.0}, None),
        ({"experts_per_token": 0}, "routing width"),
        ({"ep_size": 2}, "expert-parallel"),
        ({"enable_eplb": True}, "load balancing"),
        ({"is_lora_enabled": True}, "LoRA"),
        ({"apply_router_weight_on_input": True}, "input-side"),
        ({"enabled": False}, "disabled"),
    ],
)
def test_kernel_admission_reports_real_constraints(monkeypatch, change, reason):
    import vllm.config
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.config.kernel import KernelConfig

    kernel = KernelConfig(sm70_skinny_moe=change.get("enabled", True))
    monkeypatch.setattr(
        vllm.config,
        "get_current_vllm_config",
        lambda: SimpleNamespace(kernel_config=kernel),
    )
    monkeypatch.setattr(
        Nvfp4SkinnySm70Experts, "_supports_current_device", lambda: True
    )
    monkeypatch.setattr(torch.ops._C, "skinny_moe_qpn_sm70", object(), raising=False)
    monkeypatch.setattr(
        mk.FusedMoEExperts, "is_supported_config", lambda *args: (True, None)
    )
    config = SimpleNamespace(
        hidden_dim=change.get("hidden_dim", 256),
        intermediate_size_per_partition=change.get(
            "intermediate_size_per_partition", 128
        ),
        in_dtype=change.get("in_dtype", torch.float16),
        has_bias=change.get("has_bias", False),
        is_lora_enabled=change.get("is_lora_enabled", False),
        apply_router_weight_on_input=change.get("apply_router_weight_on_input", False),
        swiglu_limit=change.get("swiglu_limit"),
        experts_per_token=change.get("experts_per_token", 3),
        moe_parallel_config=SimpleNamespace(
            ep_size=change.get("ep_size", 1),
            enable_eplb=change.get("enable_eplb", False),
        ),
    )
    supported, actual = Nvfp4SkinnySm70Experts.is_supported_config(
        Nvfp4SkinnySm70Experts, config, None, None, mk.FusedMoEActivationFormat.Standard
    )
    assert kernel.sm70_skinny_moe_applicable
    assert supported == (reason is None)
    if reason is not None:
        assert reason in actual


# ---------------------------------------------------------------------------
# Kernels, on SM70 and SM75
# ---------------------------------------------------------------------------


def _devices(capability: tuple[int, int]) -> list[int]:
    if not current_platform.is_cuda():
        return []
    return [
        i
        for i in range(torch.accelerator.device_count())
        if current_platform.get_device_capability(i) == capability
    ]


@pytest.fixture(params=[(7, 0), (7, 5)], ids=["sm70", "sm75"])
def device(request) -> torch.device:
    devices = _devices(request.param)
    if not devices:
        pytest.skip(f"no GPU with capability {request.param}")
    torch.accelerator.set_device_index(devices[0])
    return torch.device("cuda", devices[0])


@pytest.fixture(params=list(QpnFragmentOrder), ids=lambda o: o.name.lower())
def order(request, device) -> QpnFragmentOrder:
    if request.param == QpnFragmentOrder.M16N8K8 and not (
        current_platform.has_device_capability(75, device_id=device.index)
    ):
        pytest.skip("the m16n8k8 MMA needs SM75 or later")
    return request.param


def _nvfp4_expert(generator, rows, cols):
    codes = torch.randint(0, 256, (rows, cols // 2), generator=generator)
    scales = (torch.rand(rows, cols // 16, generator=generator) * 1.5 + 0.25).to(
        torch.float8_e4m3fn
    )
    return codes.to(torch.uint8), scales.view(torch.uint8)


def _nvfp4_weight(codes, scales, global_scale):
    values = break_fp4_bytes(codes, torch.float32)
    block = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
    return values * block * global_scale


@pytest.mark.parametrize("m", [1, 5, 8, 12, 16])
def test_qpn_gemm_matches_the_dequantized_weights(device, m):
    generator = torch.Generator().manual_seed(3)
    rows, cols, global_scale = 128, 512, 0.37
    codes, scales = _nvfp4_expert(generator, rows, cols)
    x = torch.randn(m, cols, generator=generator).to(torch.float16) * 0.1
    reference = x.float() @ _nvfp4_weight(codes, scales, global_scale).T

    qc, qs = qpn_prepack(
        codes.to(device), scales.to(device), 16, QpnFragmentOrder.M8N8K4
    )
    out = torch.ops._C.skinny_qpn_gemm_sm70(x.to(device), qc, qs, global_scale, rows)

    torch.testing.assert_close(out.float().cpu(), reference, rtol=2e-2, atol=2e-3)


def _check_moe_qpn_mxfp4(device, order, rows, cols, tokens, splitk):
    generator = torch.Generator().manual_seed(1)
    experts = 2
    codes = torch.randint(0, 256, (experts, rows, cols // 2), generator=generator)
    codes = codes.to(torch.uint8)
    scales = (
        torch.randint(0, 8, (experts, rows, cols // 32), generator=generator) + 112
    ).to(torch.uint8)
    hidden = torch.randn(tokens, cols, generator=generator).to(torch.float16)

    reference = []
    for e in range(experts):
        values = break_fp4_bytes(codes[e], torch.float32)
        weight = values * _pow2(scales[e]).repeat_interleave(32, dim=1).float()
        reference.append(hidden.float() @ weight.T)

    rebased = scales.clone()
    global_scale = rebase_e8m0_for_fp16(rebased)
    w = codes.to(device)
    s = rebased.to(device)
    for e in range(experts):
        qc, qs = qpn_prepack(w[e], s[e], 32, order)
        w[e].view(-1).copy_(qc)
        s[e].view(-1).copy_(qs)

    x = hidden.to(device)
    for e in range(experts):
        perm = torch.arange(tokens, dtype=torch.int32, device=device)
        gids = torch.full((tokens,), e, dtype=torch.int32, device=device)
        goff = torch.full((tokens + 1,), tokens, dtype=torch.int32, device=device)
        goff[0] = 0
        out = torch.empty((tokens, rows), dtype=torch.float16, device=device)
        torch.ops._C.skinny_moe_qpn_sm70(
            x,
            w,
            s,
            global_scale.to(device),
            perm,
            gids,
            goff,
            1,
            out,
            False,
            tokens,
            splitk,
            1,
            order,
        )
        torch.testing.assert_close(
            out.float().cpu(), reference[e], rtol=2e-2, atol=2e-2
        )


@pytest.mark.parametrize("tokens", [5, 40])
@pytest.mark.parametrize("cols", [256, 320, 4096])
def test_moe_qpn_mxfp4_mode_matches_the_checkpoint_scales(device, order, cols, tokens):
    _check_moe_qpn_mxfp4(device, order, 64, cols, tokens, grouped_splitk(cols, order))


@pytest.mark.parametrize("tokens", [5, 40])
@pytest.mark.parametrize("splitk, cols", [(4, 256), (8, 256), (10, 320), (16, 256)])
def test_moe_qpn_takes_one_column_tile_when_n_is_not_a_multiple_of_64(
    device, order, splitk, cols, tokens
):
    # Loading admits N % 32; a CTA's two column tiles need N % 64, so N = 96
    # has to fall back to one tile instead of failing at the launch.
    if order == QpnFragmentOrder.M16N8K8 and splitk not in (4, 8):
        pytest.skip("the m16n8k8 kernel instantiates split-K 4 and 8")
    _check_moe_qpn_mxfp4(device, order, 96, cols, tokens, splitk)


@pytest.mark.parametrize(
    "counts", [[300, 1, 33], [520, 0, 70, 9], [32, 32, 32], [257, 3]], ids=str
)
def test_moe_qpn_multi_pass_groups_cover_every_row(device, order, counts):
    # Prefill shapes (more than 8 rows per expert on average) take several passes
    # per expert: groups of many 32-row passes, a last pass that is not full and
    # experts without rows must all land in place.
    generator = torch.Generator().manual_seed(2)
    experts, rows, cols = len(counts), 128, 256
    tokens = sum(counts)
    codes = torch.randint(0, 256, (experts, rows, cols // 2), generator=generator).to(
        torch.uint8
    )
    scales = (
        torch.randint(0, 8, (experts, rows, cols // 32), generator=generator) + 112
    ).to(torch.uint8)
    hidden = torch.randn(tokens, cols, generator=generator).to(torch.float16)

    reference = torch.empty(tokens, rows)
    start = 0
    for e, count in enumerate(counts):
        values = break_fp4_bytes(codes[e], torch.float32)
        weight = values * _pow2(scales[e]).repeat_interleave(32, dim=1).float()
        reference[start : start + count] = hidden[start : start + count].float() @ (
            weight.T
        )
        start += count

    rebased = scales.clone()
    global_scale = rebase_e8m0_for_fp16(rebased)
    w = codes.to(device)
    s = rebased.to(device)
    for e in range(experts):
        qc, qs = qpn_prepack(w[e], s[e], 32, order)
        w[e].view(-1).copy_(qc)
        s[e].view(-1).copy_(qs)

    # Compact routing: only experts with rows get a group, the rest is padding.
    gids = torch.zeros(tokens, dtype=torch.int32)
    goff = torch.full((tokens + 1,), tokens, dtype=torch.int32)
    group, start = 0, 0
    for e, count in enumerate(counts):
        if count:
            gids[group], goff[group] = e, start
            group, start = group + 1, start + count
    out = torch.empty((tokens, rows), dtype=torch.float16, device=device)
    torch.ops._C.skinny_moe_qpn_sm70(
        hidden.to(device),
        w,
        s,
        global_scale.to(device),
        torch.arange(tokens, dtype=torch.int32, device=device),
        gids.to(device),
        goff.to(device),
        1,
        out,
        False,
        tokens,
        grouped_splitk(cols, order),
        1,
        order,
    )
    torch.testing.assert_close(out.float().cpu(), reference, rtol=2e-2, atol=2e-2)


def _wide_scales(generator, rows, cols, spread):
    """fp8-e4m3 scale bytes (finite, positive) whose rows span exactly `spread`.

    The rows start in the subnormals so that even a span of 63 ends near 2.0
    (byte 0x41): the kernels fold the global scale times 2^14 into an fp16 scale,
    which larger scales overflow, and a NaN reference equals nothing.
    """
    low = 1 + torch.randint(0, 2, (rows, 1), generator=generator)
    delta = torch.randint(0, spread + 1, (rows, cols // 16), generator=generator)
    delta[:, 0] = 0
    delta[:, 1] = spread
    return (low + delta).to(torch.uint8)


@pytest.mark.parametrize(
    ("scale_bits", "spread"),
    [(5, None), (6, 40), (6, 63)],
    ids=["five_bits", "six_bits_span_40", "six_bits_span_63"],
)
@pytest.mark.parametrize("rows", [128, 96])
@pytest.mark.parametrize(
    "counts", [[1, 2, 1, 0], [5, 0, 0, 3], [300, 1, 33, 9], [32, 32, 32, 32]], ids=str
)
def test_moe_qpn_packed_scales_give_the_raster_result(
    device, order, counts, rows, scale_bits, spread
):
    # The kernels read the five- or six-bit planes in place, decode and prefill
    # instances on both fragment orders: each must equal the run on the raster the
    # planes were encoded from, bit for bit. A six-bit span above 31 puts bit five
    # of the scale bytes into play, which a five-bit decode would drop. N = 96 takes
    # one column tile per CTA.
    generator = torch.Generator().manual_seed(3)
    experts, cols = len(counts), 256
    tokens = sum(counts)
    codes, scales = [], []
    for _ in range(experts):
        c, sc = _nvfp4_expert(generator, rows, cols)
        if spread is not None:
            sc = _wide_scales(generator, rows, cols, spread)
        codes.append(c)
        scales.append(sc)
    w = torch.stack(codes).to(device)
    raster = torch.empty(
        experts, rows // 32 * (cols // 16) * 32, dtype=torch.uint8, device=device
    )
    for e in range(experts):
        qc, qs = qpn_prepack(w[e], scales[e].to(device), 16, order)
        w[e].view(-1).copy_(qc)
        raster[e].copy_(qs.reshape(-1))
    planes = encode_scales(raster, cols // 16, scale_bits)
    gscales = (torch.rand(experts, generator=generator) * 0.2 + 0.05).to(device)
    hidden = torch.randn(tokens, cols, generator=generator).to(torch.float16)

    gids = torch.zeros(tokens, dtype=torch.int32)
    goff = torch.full((tokens + 1,), tokens, dtype=torch.int32)
    group, start = 0, 0
    for e, count in enumerate(counts):
        if count:
            gids[group], goff[group] = e, start
            group, start = group + 1, start + count

    def run(scale_raster, packed):
        out = torch.empty((tokens, rows), dtype=torch.float16, device=device)
        extra = (planes.base, planes.nib, planes.hi) if packed else ()
        torch.ops._C.skinny_moe_qpn_sm70(
            hidden.to(device),
            w,
            scale_raster,
            gscales,
            torch.arange(tokens, dtype=torch.int32, device=device),
            gids.to(device),
            goff.to(device),
            1,
            out,
            False,
            tokens,
            grouped_splitk(cols, order),
            0,
            order,
            *extra,
        )
        return out

    expected = run(raster, False)
    assert torch.isfinite(expected).all()
    scratch = torch.zeros_like(raster)  # the op writes the routed experts' rows
    assert torch.equal(run(scratch, True), expected)


@pytest.mark.parametrize("splitk", [1, 2, 4])
@pytest.mark.parametrize("scale_bits", [5, 6])
def test_moe_qpn_refuses_packed_scales_at_the_raster_split_k(
    device, scale_bits, splitk
):
    # The m8n8k4 split-K 1, 2 and 4 kernels read the scale raster, which packed
    # planes of either width replace: the op must refuse instead of reading it.
    generator = torch.Generator().manual_seed(4)
    experts, rows, cols, tokens = 2, 128, 256, 2
    w = torch.stack(
        [_nvfp4_expert(generator, rows, cols)[0] for _ in range(experts)]
    ).to(device)
    raster = torch.full(
        (experts, rows // 32 * (cols // 16) * 32), 56, dtype=torch.uint8, device=device
    )
    planes = encode_scales(raster, cols // 16, scale_bits)
    with pytest.raises(RuntimeError, match="splitk 8, 10 and 16"):
        torch.ops._C.skinny_moe_qpn_sm70(
            torch.zeros(tokens, cols, dtype=torch.float16, device=device),
            w,
            raster,
            torch.ones(experts, device=device),
            torch.arange(tokens, dtype=torch.int32, device=device),
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            torch.tensor([0, 1, tokens], dtype=torch.int32, device=device),
            1,
            torch.empty(tokens, rows, dtype=torch.float16, device=device),
            False,
            tokens,
            splitk,
            0,
            QpnFragmentOrder.M8N8K4,
            planes.base,
            planes.nib,
            planes.hi,
        )


@pytest.mark.parametrize(
    ("scale_mode", "scale_bits"),
    [(0, 0), (1, 0), (0, 5), (0, 6)],
    ids=["nvfp4_raster", "mxfp4_raster", "five_bit_planes", "six_bit_planes"],
)
@pytest.mark.parametrize(
    ("cols", "splitk"),
    [(128, None), (256, None), (384, None), (640, None), (320, None), (768, 16)],
    ids=str,
)
def test_moe_qpn_decode_load_ring_equals_the_prefill_path(
    device, order, cols, splitk, scale_mode, scale_bits
):
    # Decode (at most 8 rows per expert) reads the codes, scales and activation
    # rows through a load ring (kDecodeRing groups ahead); prefill (more than 8 rows
    # per expert on average) takes the staged path without it. Both sum every
    # row over the same groups in the same order, so each decode row must equal
    # the same row of the prefill run bit for bit. The widths give warp slices
    # of 1 (K = 128), 2 (256, and 320 on 10 warps), 3 (384, and 768 on 16
    # warps) and 5 (640) groups: a slice shorter than, or not a multiple of,
    # the ring depth must neither drop a group nor read one past its end. The
    # float references at 2e-2 elsewhere would hide a dropped group in the
    # packed variants, and their widths all give even slices.
    if splitk is not None and order != QpnFragmentOrder.M8N8K4:
        pytest.skip("only the m8n8k4 kernel runs 16 warps")
    if scale_mode == 1 and scale_bits:
        pytest.skip("packed planes carry NVFP4 scales")
    generator = torch.Generator().manual_seed(11)
    decode_counts = [8, 1, 0, 5, 3]
    experts, rows = len(decode_counts), 128
    prefill_count = 12  # per expert, empty or not: 12 > 8 rows on average
    group_size = 32 if scale_mode == 1 else 16
    codes = torch.randint(0, 256, (experts, rows, cols // 2), generator=generator)
    codes = codes.to(torch.uint8)
    if scale_mode == 1:
        scales = (
            torch.randint(0, 8, (experts, rows, cols // 32), generator=generator) + 112
        ).to(torch.uint8)
        global_scale = rebase_e8m0_for_fp16(scales).to(device)
    else:
        scales = torch.stack(
            [
                _wide_scales(generator, rows, cols, 40)
                if scale_bits == 6
                else _nvfp4_expert(generator, rows, cols)[1]
                for _ in range(experts)
            ]
        )
        global_scale = (torch.rand(experts, generator=generator) * 0.2 + 0.05).to(
            device
        )
    w = codes.to(device)
    raster = torch.empty(
        experts,
        rows // 32 * (cols // group_size) * 32,
        dtype=torch.uint8,
        device=device,
    )
    for e in range(experts):
        qc, qs = qpn_prepack(w[e], scales[e].to(device), group_size, order)
        w[e].view(-1).copy_(qc)
        raster[e].copy_(qs.reshape(-1))
    extra: tuple[torch.Tensor, ...] = ()
    if scale_bits:
        planes = encode_scales(raster, cols // 16, scale_bits)
        extra = (planes.base, planes.nib, planes.hi)

    prefill_tokens = prefill_count * experts
    hidden = torch.randn(prefill_tokens, cols, generator=generator).to(torch.float16)
    # Expert e's first rows are its decode rows; the prefill run keeps the rest
    # of its block as filler.
    decode_rows = [
        e * prefill_count + i
        for e, count in enumerate(decode_counts)
        for i in range(count)
    ]

    def run(x, counts):
        tokens = x.shape[0]
        gids = torch.zeros(tokens, dtype=torch.int32)
        goff = torch.full((tokens + 1,), tokens, dtype=torch.int32)
        group, start = 0, 0
        for e, count in enumerate(counts):
            if count:
                gids[group], goff[group] = e, start
                group, start = group + 1, start + count
        out = torch.empty((tokens, rows), dtype=torch.float16, device=device)
        torch.ops._C.skinny_moe_qpn_sm70(
            x.to(device),
            w,
            raster,
            global_scale,
            torch.arange(tokens, dtype=torch.int32, device=device),
            gids.to(device),
            goff.to(device),
            1,
            out,
            False,
            tokens,
            splitk or grouped_splitk(cols, order),
            scale_mode,
            order,
            *extra,
        )
        return out.cpu()

    decode = run(hidden[decode_rows], decode_counts)
    prefill = run(hidden, [prefill_count] * experts)
    assert torch.equal(decode, prefill[decode_rows])


def _nvfp4_moe(generator, num_experts, hidden_size, intermediate):
    w13, s13, w2, s2 = [], [], [], []
    for _ in range(num_experts):
        c, s = _nvfp4_expert(generator, 2 * intermediate, hidden_size)
        w13.append(c)
        s13.append(s)
        c, s = _nvfp4_expert(generator, hidden_size, intermediate)
        w2.append(c)
        s2.append(s)
    g1 = torch.rand(num_experts, generator=generator) * 0.2 + 0.05
    g2 = torch.rand(num_experts, generator=generator) * 0.2 + 0.05
    return torch.stack(w13), torch.stack(s13), torch.stack(w2), torch.stack(s2), g1, g2


def _reference_moe(
    x, w13, s13, w2, s2, g1, g2, topk_weights, topk_ids, swiglu_limit=None
):
    out = torch.zeros(x.size(0), w2.size(1))
    for t in range(x.size(0)):
        for j in range(topk_ids.size(1)):
            e = int(topk_ids[t, j])
            h = x[t].float() @ _nvfp4_weight(w13[e], s13[e], float(g1[e])).T
            gate, up = h.chunk(2)
            if swiglu_limit is not None:
                gate = gate.clamp(max=swiglu_limit)
                up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
            h = torch.nn.functional.silu(gate) * up
            y = h @ _nvfp4_weight(w2[e], s2[e], float(g2[e])).T
            out[t] += float(topk_weights[t, j]) * y
    return out


def _skinny_experts(device, order, w13, s13, w2, s2, g1, g2, gemm1_clamp_limit=None):
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(
        gemm1_clamp_limit=gemm1_clamp_limit,
        _w1=SimpleNamespace(scale=s13),
        _w2=SimpleNamespace(scale=s2),
    )
    experts._scale_mode = 0
    experts._fragment_order = order
    experts._w1_block_scales = s13
    experts._w2_block_scales = s2
    experts._csf_planes = None
    experts._packed_scales = None
    experts._scale_caches = _ScaleCaches(
        g1=g1.tolist(),
        g2=g2.tolist(),
        g1_t=g1.to(device),
        g2_t=g2.to(device),
        w1_scales_u8=s13,
        w2_scales_u8=s2,
    )
    return experts


@pytest.mark.parametrize("path", ["grouped", "dispatch"])
@pytest.mark.parametrize("num_tokens", [1, 6, 40])
def test_both_serving_paths_match_the_reference(device, order, path, num_tokens):
    generator = torch.Generator().manual_seed(4)
    num_experts, hidden_size, intermediate, top_k = 8, 256, 128, 3
    w13, s13, w2, s2, g1, g2 = _nvfp4_moe(
        generator, num_experts, hidden_size, intermediate
    )
    x = torch.randn(num_tokens, hidden_size, generator=generator).to(torch.float16)
    x = x * 0.1
    topk_ids = torch.stack(
        [torch.randperm(num_experts, generator=generator)[:top_k] for _ in x]
    )
    topk_weights = torch.rand(num_tokens, top_k, generator=generator)
    reference = _reference_moe(x, w13, s13, w2, s2, g1, g2, topk_weights, topk_ids)

    w13_d, s13_d, w2_d, s2_d = (t.to(device) for t in (w13, s13, w2, s2))
    for e in range(num_experts):
        for w, s in ((w13_d, s13_d), (w2_d, s2_d)):
            qc, qs = qpn_prepack(w[e], s[e], 16, order)
            w[e].view(-1).copy_(qc)
            s[e].view(-1).copy_(qs)
    experts = _skinny_experts(device, order, w13_d, s13_d, w2_d, s2_d, g1, g2)
    output = torch.empty(num_tokens, hidden_size, dtype=torch.float16, device=device)
    args = dict(
        output=output,
        hidden_states=x.to(device),
        w1=w13_d,
        w2=w2_d,
        topk_weights=topk_weights.to(device),
        topk_ids=topk_ids.to(device),
        activation=MoEActivation.SILU,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    if path == "grouped":
        experts._apply_grouped(**args)
    else:
        experts.apply(
            **args,
            global_num_experts=num_experts,
            a1q_scale=None,
            a2_scale=None,
            workspace13=None,
            workspace2=None,
            expert_tokens_meta=None,
        )

    # fp16 is handed between the GEMMs and the activation; the largest error
    # measured against this fp32 reference is about 0.1% of the output
    # scale on both cards and both paths.
    scale = reference.abs().max().item()
    torch.testing.assert_close(
        output.float().cpu(), reference, rtol=0, atol=3e-3 * scale
    )


def _mxfp4_moe(generator, num_experts, hidden_size, intermediate):
    """MXFP4 experts: E8M0 bytes per 32 codes, and the same scales as fp8 per 16."""
    w13 = torch.randint(
        0, 256, (num_experts, 2 * intermediate, hidden_size // 2), generator=generator
    ).to(torch.uint8)
    w2 = torch.randint(
        0, 256, (num_experts, hidden_size, intermediate // 2), generator=generator
    ).to(torch.uint8)
    e13 = torch.randint(
        120,
        124,
        (num_experts, 2 * intermediate, hidden_size // 32),
        generator=generator,
    ).to(torch.uint8)
    e2 = torch.randint(
        120, 124, (num_experts, hidden_size, intermediate // 32), generator=generator
    ).to(torch.uint8)

    def as_fp8_per_16(e8m0):
        fp8 = _pow2(e8m0).repeat_interleave(2, -1).to(torch.float8_e4m3fn)
        return fp8.view(torch.uint8)

    ones = torch.ones(num_experts)
    return w13, e13, as_fp8_per_16(e13), w2, e2, as_fp8_per_16(e2), ones, ones


def _swiglu_limit_case(
    device,
    num_tokens,
    fmt,
    *,
    num_experts=8,
    # The vec4 w13 kernel reads its K groups in pairs per split: hidden 512
    # gives split-K 16 two 16-code groups each (hidden 256 would give one).
    hidden_size=512,
    intermediate=128,
    top_k=3,
    small_w13_global_scale=False,
):
    """A layer whose gemm1_clamp_limit cuts a real share of the gate/up values.

    The experts go through process_weights_after_loading in the fragment order
    of the card, so the kernels read the layout of a served layer: NVFP4 in the
    vec4 w13 layout (w13 scale mode 3, GLM-5.3-Flash) on m8n8k4 cards and in the
    plain layout (mode 0) on m16n8k8 cards, MXFP4 in E8M0 mode 1 (DeepSeek-V4).
    """
    generator = torch.Generator().manual_seed(4)
    order = qpn_fragment_order(device.index)
    if fmt == "nvfp4":
        w13, s13, w2, s2, g1, g2 = _nvfp4_moe(
            generator, num_experts, hidden_size, intermediate
        )
        ref_s13, ref_s2 = s13, s2
        w13_scale_mode = 3 if order == QpnFragmentOrder.M8N8K4 else 0
        experts_cls = Nvfp4SkinnySm70Experts
    else:
        w13, s13, ref_s13, w2, s2, ref_s2, g1, g2 = _mxfp4_moe(
            generator, num_experts, hidden_size, intermediate
        )
        experts_cls, w13_scale_mode = Mxfp4SkinnySm70Experts, 1
    if small_w13_global_scale:
        # At most 0.015 the fused kernel folds the fp8 scale bias into the
        # global factor (fold256), a branch of its own.
        g1 = g1 * 0.05
    x = torch.randn(num_tokens, hidden_size, generator=generator).to(torch.float16)
    x = x * 0.1
    topk_ids = torch.stack(
        [torch.randperm(num_experts, generator=generator)[:top_k] for _ in x]
    )
    topk_weights = torch.rand(num_tokens, top_k, generator=generator)
    gate_up = torch.stack(
        [
            x[t].float() @ _nvfp4_weight(w13[e], ref_s13[e], float(g1[e])).T
            for t in range(num_tokens)
            for e in topk_ids[t].tolist()
        ]
    )
    # Half the largest magnitude: the limit cuts a real share of the values.
    limit = 0.5 * gate_up.abs().max().item()
    weights = (w13, ref_s13, w2, ref_s2, g1, g2, topk_weights, topk_ids)
    reference = _reference_moe(x, *weights, swiglu_limit=limit)
    unclamped = _reference_moe(x, *weights)
    assert (unclamped - reference).abs().max().item() > 3e-2 * (
        reference.abs().max().item()
    )

    w13_d, s13_d, w2_d, s2_d = (t.to(device) for t in (w13, s13, w2, s2))
    experts = _experts_with_rasters(experts_cls, s13_d, s2_d)
    experts._scale_mode = 0
    experts._fragment_order = order
    experts._csf_planes = None
    experts._packed_scales = None
    layer = SimpleNamespace(
        w13_weight=SimpleNamespace(data=w13_d),
        w2_weight=SimpleNamespace(data=w2_d),
    )
    experts.process_weights_after_loading(layer)
    assert experts._w13_scale_mode == w13_scale_mode
    experts.quant_config = SimpleNamespace(
        gemm1_clamp_limit=limit, g1_alphas=g1.to(device), g2_alphas=g2.to(device)
    )
    experts._scale_caches = None
    args = dict(
        hidden_states=x.to(device),
        w1=w13_d,
        w2=w2_d,
        topk_weights=topk_weights.to(device),
        topk_ids=topk_ids.to(device),
        activation=MoEActivation.SILU,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    return experts, args, reference, num_experts


_W13_SILU = "skinny_moe_qpn_w13_silu_sm70"
_PREFILL = "skinny_moe_qpn_prefill_sm70"


def _triton_steps_in_torch(monkeypatch) -> None:
    """Run the grouped path's Triton steps as their torch references (no GPU)."""

    def reduce_reference(expert_rows, topk_weights, output):
        tokens, top_k = topk_weights.shape
        output.copy_(
            weighted_reduce_rows(
                expert_rows.view(tokens, top_k, -1), topk_weights, output.dtype
            )
        )

    monkeypatch.setattr(skinny_moe_module, "group_routing", group_routing_reference)
    monkeypatch.setattr(skinny_moe_module, "_mtp_weighted_reduce", reduce_reference)


def _record_kernel_calls(monkeypatch, *names, run=True):
    """Replace torch.ops._C kernels by recorders; run=True still calls them.

    With run=False no kernel runs, and the Triton steps run in torch.
    """
    calls = []
    if not run:
        _triton_steps_in_torch(monkeypatch)
    for name in names:
        real = getattr(torch.ops._C, name) if run else None

        def call(*args, _name=name, _real=real):
            calls.append((_name, args))
            if _real is not None:
                _real(*args)

        monkeypatch.setattr(torch.ops._C, name, call, raising=False)
    return calls


def _swiglu_limits(calls):
    # Both kernels take the limit as their last argument. The type keeps an
    # older last argument (scale_mode 0, scale_0125 False) from passing as 0.0.
    return [(name, type(args[-1]), args[-1]) for name, args in calls]


def _expected_swiglu_calls(experts, kernel, limit):
    # Both kernels read the m8n8k4 order only; m16n8k8 weights take the grouped
    # operator and the unfused activation, which applies the limit through
    # swiglu_limit_func.
    if experts._fragment_order != QpnFragmentOrder.M8N8K4:
        return []
    return [(kernel, float, limit)]


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("path", ["grouped", "dispatch"])
@pytest.mark.parametrize("num_tokens", [1, 6, 40, 96])
def test_skinny_paths_apply_the_swiglu_limit(
    monkeypatch, device, fmt, path, num_tokens
):
    # DeepSeek-V4 (MXFP4) and GLM-5.3-Flash (NVFP4) set gemm1_clamp_limit
    # (their swiglu_limit, 10.0) in the quant config. The grouped path takes
    # the fused w13 + SiLU kernel up to 256 tokens a chunk, and at any size in
    # the vec4 w13 layout (split-K 16 for hidden 512); from 64 tokens on the
    # dispatch takes the prefill kernel. Both must apply the limit themselves.
    experts, args, reference, num_experts = _swiglu_limit_case(device, num_tokens, fmt)
    calls = _record_kernel_calls(monkeypatch, _W13_SILU, _PREFILL)
    output = torch.empty(
        num_tokens, reference.size(1), dtype=torch.float16, device=device
    )
    if path == "grouped":
        experts._apply_grouped(output=output, **args)
    else:
        experts.apply(
            output=output,
            **args,
            global_num_experts=num_experts,
            a1q_scale=None,
            a2_scale=None,
            workspace13=None,
            workspace2=None,
            expert_tokens_meta=None,
        )
    limit = experts.quant_config.gemm1_clamp_limit
    kernel = _PREFILL if path == "dispatch" and num_tokens >= 64 else _W13_SILU
    assert _swiglu_limits(calls) == _expected_swiglu_calls(experts, kernel, limit)
    scale = reference.abs().max().item()
    torch.testing.assert_close(
        output.float().cpu(), reference, rtol=0, atol=3e-3 * scale
    )


@pytest.mark.parametrize(
    "num_tokens,num_experts,small_w13_global_scale,w1_splitk",
    [
        # hidden 2048, top-8, up to 8 tokens, split-K 8: the K=2048 kernel of
        # the vec4 layout; up to 128 CTAs (4 x 8) one launch bound, above
        # (4 x 64) the other; with a global scale <= 0.015 its fold256
        # branch, where 6 tokens over 8 experts fill both row halves.
        (6, 8, True, 8),
        (8, 64, True, 8),
        (6, 8, False, 8),
        # 9 to 64 tokens with split-K 8 take the multi-row instance (#1751):
        # with fold256, 16 rows per weight read (12 and 40 rows per expert
        # over 8 experts fill both row halves, 40 over three blocks; 12
        # tokens over 64 experts hold at most 8 rows per expert and take
        # the fold256 shortcut, not the multi-row path), without it the
        # general K=2048 epilogue.
        (12, 8, True, 8),
        (12, 64, True, 8),
        (40, 8, True, 8),
        (12, 8, False, 8),
        # 13 to 28 tokens take split-K 4, the two-buffer epilogue.
        (16, 8, False, 4),
    ],
)
def test_qwen4_shape_fused_kernel_applies_the_swiglu_limit(
    monkeypatch, device, num_tokens, num_experts, small_w13_global_scale, w1_splitk
):
    # The Qwen4-35B shape (hidden 2048, intermediate 128, top-8) selects
    # instances of the fused w13 + SiLU kernel of their own; any NVFP4 layer
    # of that shape with a limit runs them.
    hidden_size = 2048
    assert (
        skinny_w1_splitk(num_tokens, hidden_size, QpnFragmentOrder.M8N8K4) == w1_splitk
    )
    experts, args, reference, _ = _swiglu_limit_case(
        device,
        num_tokens,
        "nvfp4",
        num_experts=num_experts,
        hidden_size=hidden_size,
        top_k=8,
        small_w13_global_scale=small_w13_global_scale,
    )
    if small_w13_global_scale:
        assert experts.quant_config.g1_alphas.abs().max().item() <= 0.015
    calls = _record_kernel_calls(monkeypatch, _W13_SILU, _PREFILL)
    output = torch.empty(
        num_tokens, reference.size(1), dtype=torch.float16, device=device
    )
    experts._apply_grouped(output=output, **args)
    limit = experts.quant_config.gemm1_clamp_limit
    assert _swiglu_limits(calls) == _expected_swiglu_calls(experts, _W13_SILU, limit)
    scale = reference.abs().max().item()
    torch.testing.assert_close(
        output.float().cpu(), reference, rtol=0, atol=3e-3 * scale
    )


def _shared_prefill_inputs(num_tokens, shared_output):
    # A runner and shared output that let the prefill kernel take the layer
    # (case B: routed + shared in its epilogue, no shared gate).
    layer = torch.nn.Module()
    layer.runner = SimpleNamespace(
        routed_scaling_factor=1.0,
        _fused_output_is_reduced=False,
        routed_output_transform=None,
    )
    shared_experts = SimpleNamespace(_output=[shared_output], _output_idx=0)
    return layer, shared_experts


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_prefill_with_shared_applies_the_swiglu_limit(monkeypatch, device, fmt):
    # The prefill kernel with the fused shared-expert add must apply the
    # limit to the routed experts and add the shared output unchanged.
    num_tokens = 96
    experts, args, reference, _ = _swiglu_limit_case(device, num_tokens, fmt)
    generator = torch.Generator().manual_seed(5)
    shared = torch.randn(num_tokens, reference.size(1), generator=generator)
    shared = (shared * reference.abs().max().item()).to(torch.float16)
    layer, shared_experts = _shared_prefill_inputs(num_tokens, shared.to(device))
    calls = _record_kernel_calls(monkeypatch, _W13_SILU, _PREFILL)
    result = experts.maybe_apply_prefill_with_shared(
        layer=layer, shared_experts=shared_experts, **args
    )
    limit = experts.quant_config.gemm1_clamp_limit
    assert _swiglu_limits(calls) == _expected_swiglu_calls(experts, _PREFILL, limit)
    if experts._fragment_order != QpnFragmentOrder.M8N8K4:
        # No prefill kernel for m16n8k8 weights: the caller takes the
        # unfused path, which applies the limit.
        assert result is None
        return
    expected = reference + shared.float()
    torch.testing.assert_close(
        result.float().cpu(),
        expected,
        rtol=0,
        atol=3e-3 * expected.abs().max().item(),
    )


@pytest.mark.parametrize("gemm1_clamp_limit,expected", [(None, 0.0), (7.0, 7.0)])
@pytest.mark.parametrize(
    "path,num_tokens,kernel",
    [
        ("grouped", 6, _W13_SILU),
        ("grouped", 96, _W13_SILU),
        ("dispatch", 96, _PREFILL),
        ("shared", 96, _PREFILL),
    ],
)
def test_swiglu_kernels_receive_the_layer_limit(
    monkeypatch, path, num_tokens, kernel, gemm1_clamp_limit, expected
):
    # Without a GPU: every path hands the layer's gemm1_clamp_limit to the
    # kernel with the built-in SwiGLU, and 0.0 (no limit) when there is none.
    num_experts, hidden, inter, top_k = 8, 256, 128, 3
    calls = _record_kernel_calls(
        monkeypatch, _W13_SILU, _PREFILL, "skinny_moe_qpn_sm70", run=False
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    w13 = torch.zeros(num_experts, 2 * inter, hidden // 2, dtype=torch.uint8)
    s13 = torch.zeros(num_experts, 2 * inter, hidden // 16, dtype=torch.uint8)
    w2 = torch.zeros(num_experts, hidden, inter // 2, dtype=torch.uint8)
    s2 = torch.zeros(num_experts, hidden, inter // 16, dtype=torch.uint8)
    g = torch.ones(num_experts)
    experts = _skinny_experts(
        "cpu",
        QpnFragmentOrder.M8N8K4,
        w13,
        s13,
        w2,
        s2,
        g,
        g,
        gemm1_clamp_limit=gemm1_clamp_limit,
    )
    # The vec4 w13 layout a served NVFP4 layer of this shape gets (m8n8k4).
    experts._w13_scale_mode = 3
    args = dict(
        hidden_states=torch.zeros(num_tokens, hidden, dtype=torch.float16),
        w1=w13,
        w2=w2,
        topk_weights=torch.ones(num_tokens, top_k),
        topk_ids=torch.arange(num_tokens * top_k).view(-1, top_k) % num_experts,
        activation=MoEActivation.SILU,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    output = torch.empty(num_tokens, hidden, dtype=torch.float16)
    if path == "grouped":
        experts._apply_grouped(output=output, **args)
    elif path == "dispatch":
        experts.apply(
            output=output,
            **args,
            global_num_experts=num_experts,
            a1q_scale=None,
            a2_scale=None,
            workspace13=None,
            workspace2=None,
            expert_tokens_meta=None,
        )
    else:
        layer, shared_experts = _shared_prefill_inputs(num_tokens, output)
        assert (
            experts.maybe_apply_prefill_with_shared(
                layer=layer, shared_experts=shared_experts, **args
            )
            is not None
        )
    swiglu_calls = [call for call in calls if call[0] != "skinny_moe_qpn_sm70"]
    assert _swiglu_limits(swiglu_calls) == [(kernel, float, expected)]


@pytest.mark.parametrize("name", [_W13_SILU, _PREFILL])
def test_swiglu_kernel_schemas_default_to_no_limit(name):
    # Callers without a limit (Qwen4 HCX, the FP8 skinny MoE) keep their
    # calls: the new argument comes last and defaults to 0.0, no limit.
    if not hasattr(torch.ops._C, name):
        pytest.skip(f"{name} is not built")
    arguments = getattr(torch.ops._C, name).default._schema.arguments
    assert arguments[-1].name == "swiglu_limit"
    assert str(arguments[-1].type) == "float"
    assert arguments[-1].default_value == 0.0


@pytest.mark.parametrize("skewed", [False, True], ids=["uniform", "skewed"])
def test_large_mxfp4_dispatch_matches_reference(device, order, skewed):
    generator = torch.Generator().manual_seed(42)
    tokens, experts_count, hidden, intermediate, top_k = 513, 4, 256, 128, 2
    w13 = torch.randint(
        0,
        256,
        (experts_count, 2 * intermediate, hidden // 2),
        generator=generator,
        dtype=torch.uint8,
    )
    w2 = torch.randint(
        0,
        256,
        (experts_count, hidden, intermediate // 2),
        generator=generator,
        dtype=torch.uint8,
    )
    s13 = torch.randint(
        120,
        124,
        (experts_count, 2 * intermediate, hidden // 32),
        generator=generator,
        dtype=torch.uint8,
    )
    s2 = torch.randint(
        120,
        124,
        (experts_count, hidden, intermediate // 32),
        generator=generator,
        dtype=torch.uint8,
    )
    nv_s13 = (
        _pow2(s13).repeat_interleave(2, -1).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    nv_s2 = _pow2(s2).repeat_interleave(2, -1).to(torch.float8_e4m3fn).view(torch.uint8)
    global_scales = torch.ones(experts_count)
    x = (torch.randn(tokens, hidden, generator=generator) * 0.1).half()
    if skewed:
        # A popular expert spread over many prefill row blocks next to a rare
        # one in a single partial block, as real routers skew.
        popularity = torch.tensor([0.85, 0.12, 0.027, 0.003])
        ids = torch.multinomial(
            popularity.expand(tokens, -1), top_k, generator=generator
        )
        rows = torch.bincount(ids.reshape(-1), minlength=experts_count)
        assert rows.max() > 4 * 32 and 0 < rows.min() < 16
    else:
        ids = torch.randint(experts_count, (tokens, top_k), generator=generator)
    weights = torch.rand(tokens, top_k, generator=generator)
    reference = _reference_moe(
        x, w13, nv_s13, w2, nv_s2, global_scales, global_scales, weights, ids
    )
    w13, s13, w2, s2 = (t.to(device) for t in (w13, s13, w2, s2))
    for e in range(experts_count):
        for w, s in ((w13, s13), (w2, s2)):
            qc, qs = qpn_prepack(w[e], s[e], 32, order)
            w[e].view(-1).copy_(qc)
            s[e].view(-1).copy_(qs)
    experts = _skinny_experts(
        device, order, w13, s13, w2, s2, global_scales, global_scales
    )
    experts._scale_mode = 1
    output = torch.empty_like(x, device=device)
    experts.apply(
        output,
        x.to(device),
        w13,
        w2,
        weights.to(device),
        ids.to(device),
        MoEActivation.SILU,
        experts_count,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
    )
    torch.testing.assert_close(
        output.float().cpu(),
        reference,
        rtol=0,
        atol=3e-3 * reference.abs().max().item(),
    )


@pytest.mark.parametrize("tokens", [1, 8, 16, 32, 64])
def test_fp8_block128_k2048_w13_silu_and_w2_fused_accuracy(device, tokens):
    """Verify FAST_K2048_FP8 W13 + w2_fused_1k/w2_fused_m64 on Qwen4 TP4 shape."""
    if not (
        hasattr(torch.ops._C, "fp8_moe_qpn8_prepack_sm70")
        and hasattr(torch.ops._C, "skinny_moe_qpn_w13_silu_sm70")
        and hasattr(torch.ops._C, "skinny_moe_qpn_w2_reduce_shared_sm70")
    ):
        pytest.skip("SM70 FP8 skinny W13/W2 ops unavailable")
    import vllm._sm70_router_C  # noqa: F401

    torch.manual_seed(17 + tokens)
    num_experts, hidden, inter, top_k = 256, 2048, 128, 8
    w13_fp8 = (torch.randn((num_experts, 2 * inter, hidden), device=device) * 0.05).to(
        torch.float8_e4m3fn
    )
    w2_fp8 = (torch.randn((num_experts, hidden, inter), device=device) * 0.05).to(
        torch.float8_e4m3fn
    )
    w13_scale = (
        torch.rand((num_experts, (2 * inter) // 128, hidden // 128), device=device)
        * 0.5
        + 0.25
    ).float()
    w2_scale = (
        torch.rand((num_experts, hidden // 128, inter // 128), device=device) * 0.5
        + 0.25
    ).float()

    w13_q = torch.ops._C.fp8_moe_qpn8_prepack_sm70(
        w13_fp8.contiguous().view(torch.uint8)
    )
    w2_q = torch.ops._C.fp8_moe_qpn8_prepack_sm70(w2_fp8.contiguous().view(torch.uint8))
    w13_s = (w13_scale * 256.0).half().contiguous()
    w2_s = (w2_scale * 256.0).half().contiguous()
    dummy_g = torch.ones((num_experts,), dtype=torch.float32, device=device)

    x = (
        torch.randn((tokens, hidden), dtype=torch.float16, device=device) * 0.5
    ).contiguous()
    sh_act = (
        torch.randn((tokens, inter), dtype=torch.float16, device=device) * 0.5
    ).contiguous()
    sh_down_w = (
        torch.randn((hidden, inter), dtype=torch.float16, device=device) * 0.03
    ).contiguous()
    sh_gate_w = (
        torch.randn((hidden,), dtype=torch.float16, device=device) * 0.03
    ).contiguous()

    # Skewed routing forces cnt > 16 on hot experts for tokens >= 32.
    probs = 1.0 / (
        torch.arange(1, num_experts + 1, device=device, dtype=torch.float32) ** 0.9
    )
    probs = probs / probs.sum()
    topk_ids = torch.stack(
        [torch.multinomial(probs, top_k, replacement=False) for _ in range(tokens)]
    ).to(torch.int32)
    topk_weights = (
        torch.softmax(torch.randn((tokens, top_k), device=device), dim=-1)
        .float()
        .contiguous()
    )

    slots = tokens * top_k
    perm = torch.empty(slots, dtype=torch.int32, device=device)
    gids = torch.empty(slots, dtype=torch.int32, device=device)
    goff = torch.empty(slots + 1, dtype=torch.int32, device=device)
    torch.ops.vllm_sm70_router.plan_skinny_routes_e256(
        perm, gids, goff, topk_ids.view(-1)
    )

    inter_out = torch.empty((slots, inter), dtype=torch.float16, device=device)
    torch.ops._C.skinny_moe_qpn_w13_silu_sm70(
        x, w13_q, w13_s, dummy_g, perm, gids, goff, top_k, inter_out, tokens, 8, 2
    )
    out = torch.empty((tokens, hidden), dtype=torch.float16, device=device)
    torch.ops._C.skinny_moe_qpn_w2_reduce_shared_sm70(
        out,
        inter_out,
        w2_q,
        w2_s,
        dummy_g,
        topk_weights,
        perm,
        gids,
        goff,
        x,
        sh_act,
        sh_down_w,
        sh_gate_w,
        2,
    )

    w13_ref = w13_fp8.float() * w13_scale.repeat_interleave(
        128, dim=1
    ).repeat_interleave(128, dim=2)
    w2_ref = w2_fp8.float() * w2_scale.repeat_interleave(128, dim=1).repeat_interleave(
        128, dim=2
    )
    xf = x.float()
    inter_ref = torch.zeros((slots, inter), dtype=torch.float32, device=device)
    out_ref = (sh_act.float() @ sh_down_w.float().T) * torch.sigmoid(
        xf @ sh_gate_w.float()
    ).unsqueeze(-1)
    for m in range(tokens):
        for k in range(top_k):
            e = int(topk_ids[m, k].item())
            sl = m * top_k + k
            gu = xf[m] @ w13_ref[e].T
            inter_ref[sl] = torch.nn.functional.silu(gu[:inter]) * gu[inter:]
            out_ref[m] += (inter_out[sl].float() @ w2_ref[e].T) * topk_weights[m, k]

    w13_rel = (inter_out.float() - inter_ref).norm().item() / (
        inter_ref.norm().item() + 1e-8
    )
    w2_rel = (out.float() - out_ref).norm().item() / (out_ref.norm().item() + 1e-8)
    assert w13_rel < 2e-3
    assert w2_rel < 2e-3


@pytest.mark.parametrize(
    "tokens",
    [
        # Block-FP8 K=2048 kernel up to 8 tokens (#1752): up to 128 CTAs
        # (4 tokens) one launch bound, above it the other; 8 rows on an
        # expert reach the epilogue of rows 4 to 7.
        4,
        8,
        # 9 to 64 tokens: its multi-row instance, 16 rows per weight read on
        # the experts every token takes, the up-to-8-row epilogues on the
        # others.
        16,
        40,
        64,
    ],
)
def test_fp8_block128_k2048_w13_silu_applies_the_swiglu_limit(device, tokens):
    # The fused w13 + SiLU kernel must apply the limit in the instances
    # #1752 adds for block-FP8 weights of the Qwen4 TP4 shape too.
    if not (
        hasattr(torch.ops._C, "fp8_moe_qpn8_prepack_sm70")
        and hasattr(torch.ops._C, "skinny_moe_qpn_w13_silu_sm70")
    ):
        pytest.skip("SM70 FP8 skinny W13 op unavailable")
    import vllm._sm70_router_C  # noqa: F401

    generator = torch.Generator().manual_seed(23 + tokens)
    num_experts, hidden, inter, top_k = 256, 2048, 128, 8
    w13_fp8 = (
        torch.randn((num_experts, 2 * inter, hidden), generator=generator) * 0.05
    ).to(torch.float8_e4m3fn)
    w13_scale = (
        torch.rand(
            (num_experts, (2 * inter) // 128, hidden // 128), generator=generator
        )
        * 0.5
        + 0.25
    )
    x = (torch.randn((tokens, hidden), generator=generator) * 0.5).to(torch.float16)
    # Experts 0-3 take every token (more than 8 rows from 9 tokens on),
    # experts 4-7 the first 6 (rows 4 and 5 of the up-to-8-row epilogue),
    # the remaining tokens 4 distinct experts out of 8-255.
    topk_ids = torch.stack(
        [
            torch.cat(
                [
                    torch.arange(4),
                    torch.arange(4, 8)
                    if m < 6
                    else 8 + torch.randperm(num_experts - 8, generator=generator)[:4],
                ]
            )
            for m in range(tokens)
        ]
    ).to(torch.int32)

    w13_ref = w13_fp8.float() * w13_scale.repeat_interleave(
        128, dim=1
    ).repeat_interleave(128, dim=2)
    gate_up = torch.stack(
        [x[m].float() @ w13_ref[int(e)].T for m in range(tokens) for e in topk_ids[m]]
    )
    gate, up = gate_up.chunk(2, dim=-1)
    # Half the largest magnitude: the limit cuts a real share of the values.
    limit = 0.5 * gate_up.abs().max().item()
    reference = torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(
        min=-limit, max=limit
    )
    unclamped = torch.nn.functional.silu(gate) * up
    assert (unclamped - reference).norm() > 3e-2 * reference.norm()

    slots = tokens * top_k
    perm = torch.empty(slots, dtype=torch.int32, device=device)
    gids = torch.empty(slots, dtype=torch.int32, device=device)
    goff = torch.empty(slots + 1, dtype=torch.int32, device=device)
    torch.ops.vllm_sm70_router.plan_skinny_routes_e256(
        perm, gids, goff, topk_ids.to(device).view(-1)
    )
    w13_q = torch.ops._C.fp8_moe_qpn8_prepack_sm70(
        w13_fp8.to(device).contiguous().view(torch.uint8)
    )
    w13_s = (w13_scale * 256.0).half().to(device).contiguous()
    dummy_g = torch.ones((num_experts,), dtype=torch.float32, device=device)
    inter_out = torch.empty((slots, inter), dtype=torch.float16, device=device)
    torch.ops._C.skinny_moe_qpn_w13_silu_sm70(
        x.to(device),
        w13_q,
        w13_s,
        dummy_g,
        perm,
        gids,
        goff,
        top_k,
        inter_out,
        tokens,
        skinny_w1_splitk(tokens, hidden, QpnFragmentOrder.M8N8K4, 2),
        2,
        limit,
    )
    error = (inter_out.float().cpu() - reference).norm() / reference.norm()
    assert error < 2e-3


# ---------------------------------------------------------------------------
# Dispatch by fragment order (CPU: the native operators are recorded)
# ---------------------------------------------------------------------------

_VOLTA_ONLY_MOE_OPS = (
    "skinny_moe_qpn_w13_silu_sm70",
    "skinny_moe_qpn_prefill_sm70",
)


def _record_moe_ops(
    monkeypatch, packed_launches: list[bool] | None = None
) -> list[tuple]:
    """Replace the grouped MoE operators by recorders of (name, splitk, order).

    The routing and reduction kernels are Triton; on the CPU they run as their
    torch references. ``packed_launches`` collects whether each grouped launch
    got packed (five- or six-bit) scale planes.
    """
    calls: list[tuple] = []

    def grouped(*args):
        # (..., num_tokens, splitk, scale_mode, fragment_order, packed base, nib, hi)
        calls.append(("skinny_moe_qpn_sm70", args[-6], args[-4]))
        if packed_launches is not None:
            packed_launches.append(args[-3] is not None)

    _triton_steps_in_torch(monkeypatch)
    monkeypatch.setattr(torch.ops._C, "skinny_moe_qpn_sm70", grouped, raising=False)
    for name in _VOLTA_ONLY_MOE_OPS:
        monkeypatch.setattr(
            torch.ops._C,
            name,
            lambda *args, name=name: calls.append((name, None, None)),
            raising=False,
        )
    return calls


def _qwen4_shaped_experts(order, num_tokens):
    """Hidden 2048 / intermediate 128, the shape main tuned the Volta paths for."""
    num_experts, hidden, intermediate, top_k = 4, 2048, 128, 2
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=None)
    experts._scale_mode = 0
    experts._w13_scale_mode = 0
    experts._fragment_order = order
    experts._csf_planes = None
    experts._csf_scale_entries = None
    experts._packed_scales = None
    experts._scale_caches = _ScaleCaches(
        g1=[1.0] * num_experts,
        g2=[1.0] * num_experts,
        g1_t=torch.ones(num_experts),
        g2_t=torch.ones(num_experts),
        w1_scales_u8=torch.zeros(1, dtype=torch.uint8),
        w2_scales_u8=torch.zeros(1, dtype=torch.uint8),
    )
    experts.activation = lambda *args: None
    args = dict(
        output=torch.zeros(num_tokens, hidden, dtype=torch.float16),
        hidden_states=torch.zeros(num_tokens, hidden, dtype=torch.float16),
        w1=torch.zeros(num_experts, 2 * intermediate, hidden // 2, dtype=torch.uint8),
        w2=torch.zeros(num_experts, hidden, intermediate // 2, dtype=torch.uint8),
        topk_weights=torch.ones(num_tokens, top_k),
        topk_ids=torch.randint(num_experts, (num_tokens, top_k), dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    return experts, args


@pytest.mark.parametrize("num_tokens", [1, 6, 40, 64, 130])
def test_m16n8k8_weights_only_reach_the_grouped_operator(monkeypatch, num_tokens):
    # The fused w13+SiLU, the w2 four-tile split 1 and the prefill operator read
    # the m8n8k4 fragment order; weights packed for m16n8k8 would come out wrong.
    calls = _record_moe_ops(monkeypatch)
    experts, args = _qwen4_shaped_experts(QpnFragmentOrder.M16N8K8, num_tokens)
    experts.apply(**args)
    assert [name for name, _, _ in calls] == ["skinny_moe_qpn_sm70"] * 2
    assert all(order == QpnFragmentOrder.M16N8K8 for _, _, order in calls)
    # Split-K 1 exists for m8n8k4 only; m16n8k8 takes 4 or 8.
    assert all(splitk in (4, 8) for _, splitk, _ in calls)


@pytest.mark.parametrize(
    ("num_tokens", "native_tried"),
    [(1, False), (128, False), (129, True), (512, True)],
)
def test_slot_row_reduction_tries_the_native_kernel_only_past_128_tokens(
    monkeypatch, num_tokens, native_tried
):
    _record_moe_ops(monkeypatch)
    native_calls: list[int] = []

    def native_declines(output, y2, topk_weights):
        native_calls.append(y2.shape[0])
        return False

    monkeypatch.setattr(
        custom_ops, "try_native_skinny_weighted_reduce", native_declines
    )
    # m16n8k8 has no Volta prefill operator, so every size reaches the grouped path.
    experts, args = _qwen4_shaped_experts(QpnFragmentOrder.M16N8K8, num_tokens)
    experts.apply(**args)
    assert bool(native_calls) == native_tried


def test_m8n8k4_decode_keeps_the_fused_w13_and_the_four_tile_w2(monkeypatch):
    calls = _record_moe_ops(monkeypatch)
    experts, args = _qwen4_shaped_experts(QpnFragmentOrder.M8N8K4, 6)
    experts.apply(**args)
    assert calls == [
        ("skinny_moe_qpn_w13_silu_sm70", None, None),
        ("skinny_moe_qpn_sm70", 1, QpnFragmentOrder.M8N8K4),
    ]


@pytest.mark.parametrize("order", list(QpnFragmentOrder))
def test_volta_prefill_operator_follows_the_fragment_order(monkeypatch, order):
    monkeypatch.setattr(
        torch.ops._C, "skinny_moe_qpn_prefill_sm70", object(), raising=False
    )
    experts, _ = _qwen4_shaped_experts(order, 1)
    assert experts._volta_prefill_available() == (order == QpnFragmentOrder.M8N8K4)


def _placeholder_packed(num_experts: int, bits: int) -> PackedScales:
    """Packed planes of the right container, for tests that only route."""
    return PackedScales(
        groups=4,
        base=torch.zeros(num_experts, 1, 32, dtype=torch.uint8),
        nib=torch.zeros(num_experts, 1, 2, 32, dtype=torch.uint8),
        hi=torch.zeros(num_experts, 1, 4, bits - 4, dtype=torch.int32),
    )


@pytest.mark.parametrize("bits", [5, 6])
@pytest.mark.parametrize("num_tokens", [1, 6, 24, 40, 64])
def test_packed_scales_never_reach_the_raster_reading_kernels(
    monkeypatch, num_tokens, bits
):
    # Main's fused w13+SiLU and its split-K 1, 2 and 4 kernels read the scale
    # raster; a projection on five- or six-bit planes has none. Hidden 2048 /
    # intermediate 128 is where main's tuned table picks exactly those kernels.
    packed: list[bool] = []
    calls = _record_moe_ops(monkeypatch, packed)
    experts, args = _qwen4_shaped_experts(QpnFragmentOrder.M8N8K4, num_tokens)
    experts._packed_scales = (
        _placeholder_packed(4, bits),
        _placeholder_packed(4, bits),
    )
    experts.apply(**args)
    assert [name for name, _, _ in calls] == ["skinny_moe_qpn_sm70"] * 2
    assert all(splitk in (8, 10, 16) for _, splitk, _ in calls)
    assert packed == [True, True]


@pytest.mark.parametrize("bits", [5, 6])
def test_the_raster_reading_kernels_stay_for_a_projection_without_planes(
    monkeypatch, bits
):
    # w13 on planes, w2 on a raster: w2 keeps main's four-tile kernel, w13 is the
    # grouped operator at a split-K the planes can be decoded at.
    packed: list[bool] = []
    calls = _record_moe_ops(monkeypatch, packed)
    experts, args = _qwen4_shaped_experts(QpnFragmentOrder.M8N8K4, 6)
    experts._packed_scales = (_placeholder_packed(4, bits), None)
    experts.apply(**args)
    assert calls == [
        ("skinny_moe_qpn_sm70", 8, QpnFragmentOrder.M8N8K4),
        ("skinny_moe_qpn_sm70", 1, QpnFragmentOrder.M8N8K4),
    ]
    assert packed == [True, False]


@pytest.mark.parametrize("scales", ["csf", "five_bits", "six_bits"])
def test_unstored_scales_keep_the_volta_prefill_operator_away(monkeypatch, scales):
    monkeypatch.setattr(
        torch.ops._C, "skinny_moe_qpn_prefill_sm70", object(), raising=False
    )
    experts, _ = _qwen4_shaped_experts(QpnFragmentOrder.M8N8K4, 1)
    assert experts.scale_raster_stored()
    assert experts._volta_prefill_available()
    if scales == "csf":
        experts._csf_planes = (None, None)
    elif scales == "five_bits":
        experts._packed_scales = (_placeholder_packed(4, 5), None)
    else:
        experts._packed_scales = (None, _placeholder_packed(4, 6))
    assert not experts.scale_raster_stored()
    assert not experts._volta_prefill_available()


def _csf_planes(scales: list[np.ndarray], rows, groups, projections, device):
    parts = [encode_csf32(m) for m in scales]

    def stack(name, dtype):
        return torch.stack(
            [torch.from_numpy(part[name].astype(dtype)) for part in parts]
        ).to(device)

    counts = [part["exceptions"].size for part in parts]
    return CsfExpertScales(
        rows=rows,
        groups=groups,
        projections=projections,
        bases=stack("bases", np.uint8),
        codes=stack("codes", np.uint8),
        page_bases=stack("page_bases", np.int32),
        offsets=stack("offsets", np.int32),
        exceptions=torch.from_numpy(
            np.concatenate([part["exceptions"] for part in parts]).astype(np.int32)
        ).to(device),
        exception_start=torch.tensor(
            np.concatenate(([0], np.cumsum(counts)[:-1])),
            dtype=torch.int64,
            device=device,
        ),
    )


def _spread_scales(rng, rows, groups, spread):
    """fp8-e4m3 scale bytes whose rows span `spread` (and leave csf's 4-bit window)."""
    low = 100 + rng.integers(0, 6, (rows, 1))
    scale = low + rng.integers(0, spread + 1, (rows, groups))
    scale[:, 0] = low[:, 0]
    scale[:, 1] = low[:, 0] + spread
    return scale.astype(np.uint8)


@pytest.mark.parametrize(
    ("w2_spread", "expected_bits"),
    [(26, 5), (40, 6), (63, 6), (64, None)],
    ids=["both_five_bits", "w2_six_bits", "w2_widest_six_bits", "w2_too_wide"],
)
@pytest.mark.parametrize("num_tokens", [1, 6, 40])
def test_csf_experts_give_the_same_output_as_five_bit_planes(
    device, order, w2_spread, expected_bits, num_tokens
):
    # A layer whose scale rows fit five or six bits is served from planes (the
    # smallest width that carries each projection), the same layer kept on csf
    # planes expands per call; a projection that fits neither stays on csf next
    # to a packed one. All of them must produce the same bytes.
    rng = np.random.default_rng(5)
    generator = torch.Generator().manual_seed(6)
    experts, hidden, inter, top_k = 8, 256, 128, 3
    w13 = torch.randint(0, 256, (experts, 2 * inter, hidden // 2), generator=generator)
    w2 = torch.randint(0, 256, (experts, hidden, inter // 2), generator=generator)
    w13, w2 = w13.to(torch.uint8).to(device), w2.to(torch.uint8).to(device)
    for e in range(experts):
        w13[e].view(-1).copy_(qpn_prepack(w13[e], None, 16, order)[0])
        w2[e].view(-1).copy_(qpn_prepack(w2[e], None, 16, order)[0])
    g1 = torch.rand(experts, generator=generator) * 1e-4 + 5e-5
    g2 = torch.rand(experts, generator=generator) * 1e-4 + 5e-5
    planes13 = _csf_planes(
        [_spread_scales(rng, inter, hidden // 16, 26) for _ in range(experts * 2)],
        inter,
        hidden // 16,
        2,
        device,
    )
    planes2 = _csf_planes(
        [_spread_scales(rng, hidden, inter // 16, w2_spread) for _ in range(experts)],
        hidden,
        inter // 16,
        1,
        device,
    )
    x = (torch.randn(num_tokens, hidden, generator=generator) * 0.1).half()
    topk_ids = torch.stack(
        [torch.randperm(experts, generator=generator)[:top_k] for _ in x]
    )
    topk_weights = torch.rand(num_tokens, top_k, generator=generator)

    def serve(convert: bool):
        rasters = (
            torch.zeros(
                experts, 2 * inter * (hidden // 16), dtype=torch.uint8, device=device
            ),
            torch.zeros(
                experts, hidden * (inter // 16), dtype=torch.uint8, device=device
            ),
        )
        served = _skinny_experts(device, order, w13, rasters[0], w2, rasters[1], g1, g2)
        served._csf_planes = (planes13, planes2)
        served._csf_scale_entries = qpn_scale_entries(order, device)
        if convert:
            served._packed_scales = served._csf_to_packed()
        output = torch.empty(num_tokens, hidden, dtype=torch.float16, device=device)
        served._apply_grouped(
            output=output,
            hidden_states=x.to(device),
            w1=w13,
            w2=w2,
            topk_weights=topk_weights.to(device),
            topk_ids=topk_ids.to(device),
            activation=MoEActivation.SILU,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        return output, served

    expected, _ = serve(convert=False)
    assert torch.isfinite(expected).all()
    got, served = serve(convert=True)
    assert torch.equal(got, expected)
    fits = expected_bits is not None
    packed = served._packed_scales
    assert packed[0] is not None
    assert (packed[1] is not None) == fits
    assert packed[0].bits == 5
    if fits:
        assert packed[1].bits == expected_bits
    assert (served._csf_planes is None) == fits
    # Packed projections let go of their raster, the others keep it.
    assert served.scale_rasters_released() == (True, fits)
    caches = served._scale_caches
    assert caches.w1_scales_u8.numel() == 0
    assert (caches.w2_scales_u8.numel() == 0) == fits
    assert served.quant_config._w1.scale.numel() == 0
