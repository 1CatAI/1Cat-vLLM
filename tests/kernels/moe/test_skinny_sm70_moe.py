# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Skinny QPN MoE (moe_backend="sm70_skinny") for NVFP4 and MXFP4."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    Mxfp4SkinnySm70Experts,
    Nvfp4SkinnySm70Experts,
    _ScaleCaches,
    grouped_splitk,
    nvfp4_skinny_scale_reason,
    qpn_prepack,
    rebase_e8m0_for_fp16,
    skinny_w1_splitk,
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
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    break_fp4_bytes,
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


@pytest.mark.parametrize("scale_group", [16, 32])
def test_qpn_prepack_only_permutes_the_checkpoint_bytes(scale_group):
    generator = torch.Generator().manual_seed(2)
    codes = torch.randint(0, 256, (64, 128), generator=generator).to(torch.uint8)
    scales = torch.randint(0, 256, (64, 256 // scale_group), generator=generator).to(
        torch.uint8
    )

    qc, qs = qpn_prepack(codes, scales, scale_group)

    nibbles = torch.cat([codes & 0xF, codes >> 4]).flatten()
    packed_nibbles = torch.cat([qc & 0xF, qc >> 4])
    assert torch.equal(torch.sort(packed_nibbles).values, torch.sort(nibbles).values)
    assert torch.equal(torch.sort(qs).values, torch.sort(scales.flatten()).values)


def test_qpn_prepack_refuses_shapes_the_kernels_do_not_tile():
    with pytest.raises(ValueError, match="N % 32"):
        qpn_prepack(
            torch.zeros(48, 64, dtype=torch.uint8),
            torch.zeros(48, 8, dtype=torch.uint8),
        )


def test_backend_is_registered_for_automatic_selection():
    assert map_nvfp4_backend("sm70_skinny") == NvFp4MoeBackend.SM70_SKINNY
    assert map_mxfp4_backend("sm70_skinny") == [Mxfp4MoeBackend.SM70_SKINNY]
    assert Mxfp4MoeBackend.SM70_SKINNY in _get_priority_backends()


@pytest.mark.parametrize("k", [128, 256, 320, 512, 640, 1024, 4096, 5120])
def test_grouped_launch_uses_actual_alignment(k):
    split = grouped_splitk(k, 16)
    assert (k // 16) % split == 0


@pytest.mark.parametrize("k", [0, 64, 192, 319])
def test_grouped_launch_rejects_unsupported_alignment(k):
    with pytest.raises(ValueError):
        grouped_splitk(k, 16)


@pytest.mark.parametrize("scale_mode", [0, 1])
def test_large_batches_keep_the_scale_format_and_device_routing(scale_mode):
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts._scale_mode = scale_mode
    experts._device_capability = (7, 0)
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


# (experts, top_k, hidden, inter) of the shapes whose crossover between the
# grouped path and the prefill kernel was measured per card, and of shapes that
# were not. Qwen4-35B-A3B has hidden 2048, moe_intermediate_size 512, 256
# experts, top-k 8; inter 256 and 128 are its TP2 and TP4 shards.
_QWEN4_128 = (256, 8, 2048, 128)
_QWEN4_256 = (256, 8, 2048, 256)
_QWEN4_512 = (256, 8, 2048, 512)
_DEEPSEEK_SHAPE = (256, 6, 4096, 2048)
_GLM_SHAPE = (288, 8, 4096, 2048)
# GLM's hidden and inter dims with another expert count and top-k.
_GLM_DIMS_OTHER_EXPERTS = (256, 8, 4096, 2048)
_GLM_DIMS_OTHER_TOP_K = (288, 6, 4096, 2048)
_UNMEASURED_SHAPE = (4, 2, 256, 128)
_VOLTA = (7, 0)
_TURING = (7, 5)
_NVFP4 = Nvfp4SkinnySm70Experts
_MXFP4 = Mxfp4SkinnySm70Experts
# (format, capability, shape, num_tokens, prefill): the token count on the
# threshold takes the prefill kernel, one token less the grouped path. Keys
# that are not in the table of the format keep main's flat 64-token threshold.
_PREFILL_ROUTING_CASES = [
    (_NVFP4, _VOLTA, _GLM_SHAPE, 519, False),
    (_NVFP4, _VOLTA, _GLM_SHAPE, 520, True),
    (_NVFP4, _VOLTA, _QWEN4_128, 223, False),
    (_NVFP4, _VOLTA, _QWEN4_128, 224, True),
    (_NVFP4, _VOLTA, _QWEN4_256, 191, False),
    (_NVFP4, _VOLTA, _QWEN4_256, 192, True),
    (_NVFP4, _VOLTA, _QWEN4_512, 319, False),
    (_NVFP4, _VOLTA, _QWEN4_512, 320, True),
    (_NVFP4, _TURING, _GLM_SHAPE, 527, False),
    (_NVFP4, _TURING, _GLM_SHAPE, 528, True),
    (_NVFP4, _TURING, _QWEN4_128, 159, False),
    (_NVFP4, _TURING, _QWEN4_128, 160, True),
    (_NVFP4, _TURING, _QWEN4_256, 191, False),
    (_NVFP4, _TURING, _QWEN4_256, 192, True),
    (_NVFP4, _TURING, _QWEN4_512, 351, False),
    (_NVFP4, _TURING, _QWEN4_512, 352, True),
    (_MXFP4, _VOLTA, _DEEPSEEK_SHAPE, 695, False),
    (_MXFP4, _VOLTA, _DEEPSEEK_SHAPE, 696, True),
    (_MXFP4, _TURING, _DEEPSEEK_SHAPE, 703, False),
    (_MXFP4, _TURING, _DEEPSEEK_SHAPE, 704, True),
    # The same batch takes a different path on the two cards.
    (_NVFP4, _VOLTA, _QWEN4_512, 336, True),
    (_NVFP4, _TURING, _QWEN4_512, 336, False),
    # Not in the table: main's 64 tokens. A shape needs the same hidden dim,
    # inter dim, expert count and top-k as a listed one.
    (_NVFP4, _VOLTA, _UNMEASURED_SHAPE, 63, False),
    (_NVFP4, _VOLTA, _UNMEASURED_SHAPE, 64, True),
    (_NVFP4, _TURING, _UNMEASURED_SHAPE, 63, False),
    (_NVFP4, _TURING, _UNMEASURED_SHAPE, 64, True),
    (_NVFP4, _VOLTA, _GLM_DIMS_OTHER_EXPERTS, 63, False),
    (_NVFP4, _VOLTA, _GLM_DIMS_OTHER_EXPERTS, 64, True),
    (_NVFP4, _TURING, _GLM_DIMS_OTHER_TOP_K, 63, False),
    (_NVFP4, _TURING, _GLM_DIMS_OTHER_TOP_K, 64, True),
    # The MXFP4 format does not inherit the NVFP4 entries, and the NVFP4
    # format does not hold the DeepSeek-V4 ones.
    (_MXFP4, _VOLTA, _GLM_SHAPE, 63, False),
    (_MXFP4, _VOLTA, _GLM_SHAPE, 64, True),
    (_MXFP4, _VOLTA, _QWEN4_128, 64, True),
    (_MXFP4, _TURING, _QWEN4_512, 64, True),
    (_NVFP4, _VOLTA, _DEEPSEEK_SHAPE, 64, True),
    (_NVFP4, _TURING, _DEEPSEEK_SHAPE, 64, True),
]


_PREFILL_ROUTING_IDS = [
    f"{fmt.__name__[:5].lower()}-sm{cap[0]}{cap[1]}-h{shape[2]}i{shape[3]}"
    f"e{shape[0]}k{shape[1]}-{tokens}tok-{'prefill' if prefill else 'grouped'}"
    for fmt, cap, shape, tokens, prefill in _PREFILL_ROUTING_CASES
]


def _routing_inputs(shape, num_tokens):
    num_experts, top_k, hidden, inter = shape
    # Only the shapes of the weights are read on the routing path.
    w1 = torch.empty(
        num_experts, 2 * inter, hidden // 2, dtype=torch.uint8, device="meta"
    )
    w2 = torch.empty(num_experts, hidden, inter // 2, dtype=torch.uint8, device="meta")
    x = torch.zeros(num_tokens, hidden, dtype=torch.float16)
    weights = torch.ones(num_tokens, top_k)
    ids = torch.zeros(num_tokens, top_k, dtype=torch.int64)
    return w1, w2, x, weights, ids


def _routing_experts(monkeypatch, experts_class, capability):
    """Experts of the given format on a card of the given capability whose two
    kernels only record which of them ran."""
    monkeypatch.setattr(
        torch.ops._C, "skinny_moe_qpn_prefill_sm70", object(), raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    experts = experts_class.__new__(experts_class)
    experts._scale_mode = 0
    experts._device_capability = capability
    experts.calls = []
    experts._apply_grouped = lambda output, *args: experts.calls.append("grouped")
    experts._apply_prefill = lambda output, *args, **kwargs: experts.calls.append(
        "prefill"
    )
    return experts


@pytest.mark.parametrize(
    "experts_class,capability,shape,num_tokens,prefill",
    _PREFILL_ROUTING_CASES,
    ids=_PREFILL_ROUTING_IDS,
)
def test_apply_picks_prefill_kernel_by_shape(
    monkeypatch, experts_class, capability, shape, num_tokens, prefill
):
    experts = _routing_experts(monkeypatch, experts_class, capability)
    w1, w2, x, weights, ids = _routing_inputs(shape, num_tokens)
    experts.apply(
        torch.empty_like(x),
        x,
        w1,
        w2,
        weights,
        ids,
        MoEActivation.SILU,
        shape[0],
        None,
        None,
        None,
        None,
        None,
        None,
        False,
    )
    assert set(experts.calls) == {"prefill" if prefill else "grouped"}


def test_constructor_reads_the_capability_of_the_workers_own_device(monkeypatch):
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.platforms.interface import DeviceCapability

    capabilities = {0: DeviceCapability(7, 0), 1: DeviceCapability(7, 5)}
    asked = []

    def capability_of(cls, device_id=None):
        asked.append(device_id)
        return capabilities[device_id]

    def fake_base_init(self, moe_config, quant_config):
        self.quant_config = SimpleNamespace(
            w1_scale=torch.zeros(1),
            w2_scale=torch.zeros(1),
            _w1=SimpleNamespace(scale=None),
            _w2=SimpleNamespace(scale=None),
        )

    monkeypatch.setattr(TritonExperts, "__init__", fake_base_init)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)
    # On the class, so that every capability query of the platform reads the
    # fake, also one that goes through has_device_capability.
    monkeypatch.setattr(
        type(current_platform), "get_device_capability", classmethod(capability_of)
    )

    experts = Nvfp4SkinnySm70Experts(None, None)

    # Every query asked for the worker's own device, none for device 0.
    assert set(asked) == {1}
    assert experts._device_capability == (7, 5)


def _shared_inputs(monkeypatch, experts, num_tokens, hidden):
    """A layer whose fused shared+routed epilogue is reachable (case B)."""
    import vllm._sm70_flashnext_prefill_ops as prefill_ops

    popped = []
    gate_logits = torch.zeros(num_tokens, 1, dtype=torch.float16)

    def pop(*args):
        popped.append(args)
        return gate_logits

    monkeypatch.setattr(prefill_ops, "pop_pending_shared_gate_logits", pop)
    monkeypatch.setattr(prefill_ops, "has_sm70_flashnext_prefill_ops", lambda: False)
    runner = SimpleNamespace(
        routed_scaling_factor=1.0,
        _fused_output_is_reduced=False,
        routed_output_transform=None,
        output_transform=None,
        _sm70_compiled_graph_keeps_shared_add=False,
    )
    shared_mlp = SimpleNamespace(
        _fn_defer_gate_to_moe=True,
        down_proj=SimpleNamespace(weight=torch.zeros(1)),
    )
    shared_experts = SimpleNamespace(
        _layer=shared_mlp,
        _output=[torch.zeros(num_tokens, hidden, dtype=torch.float16)],
        _output_idx=0,
    )
    return SimpleNamespace(runner=runner), shared_experts, popped, gate_logits


@pytest.mark.parametrize(
    "experts_class,capability,shape,num_tokens,prefill",
    _PREFILL_ROUTING_CASES,
    ids=_PREFILL_ROUTING_IDS,
)
def test_shared_prefill_picks_kernel_by_shape(
    monkeypatch, experts_class, capability, shape, num_tokens, prefill
):
    experts = _routing_experts(monkeypatch, experts_class, capability)
    gate_calls = []
    monkeypatch.setattr(
        torch.ops.vllm_sm70_fn_prefill,
        "shared_gate_mul_inplace",
        lambda out, logits: gate_calls.append((out, logits)),
        raising=False,
    )
    w1, w2, x, weights, ids = _routing_inputs(shape, num_tokens)
    layer, shared_experts, popped, gate_logits = _shared_inputs(
        monkeypatch, experts, num_tokens, shape[2]
    )
    out = experts.maybe_apply_prefill_with_shared(
        layer,
        x,
        w1,
        w2,
        weights,
        ids,
        MoEActivation.SILU,
        None,
        False,
        shared_experts,
    )
    # The deferred shared gate is taken from 64 tokens on, as on main, whatever
    # kernel the table picks. The grouped kernel does not apply it itself, so
    # it must be applied exactly once to the shared output.
    assert bool(popped) == (num_tokens >= 64)
    sh = shared_experts._output[0]
    expected_gate_calls = (
        [(sh, gate_logits)] if num_tokens >= 64 and not prefill else []
    )
    assert gate_calls == expected_gate_calls
    assert experts.calls == (["prefill"] if prefill else [])
    assert (out is not None) == prefill


@pytest.mark.parametrize(
    "change,reason",
    [
        ({}, None),
        ({"hidden_dim": 320, "intermediate_size_per_partition": 640}, None),
        ({"hidden_dim": 192}, "hidden dimension"),
        ({"intermediate_size_per_partition": 64}, "intermediate dimension"),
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

    qc, qs = qpn_prepack(codes.to(device), scales.to(device))
    out = torch.ops._C.skinny_qpn_gemm_sm70(x.to(device), qc, qs, global_scale, rows)

    torch.testing.assert_close(out.float().cpu(), reference, rtol=2e-2, atol=2e-3)


def test_moe_qpn_mxfp4_mode_matches_the_checkpoint_scales(device):
    generator = torch.Generator().manual_seed(1)
    experts, rows, cols, tokens = 2, 64, 256, 5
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
        qc, qs = qpn_prepack(w[e], s[e], 32)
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
            16,
            1,
            1,
        )
        torch.testing.assert_close(
            out.float().cpu(), reference[e], rtol=2e-2, atol=2e-2
        )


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


def _skinny_experts(device, w13, s13, w2, s2, g1, g2, gemm1_clamp_limit=None):
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=gemm1_clamp_limit)
    experts._scale_mode = 0
    experts._w1_block_scales = s13
    experts._w2_block_scales = s2
    experts._scale_caches = _ScaleCaches(
        g1=g1.tolist(),
        g2=g2.tolist(),
        g1_t=g1.to(device),
        g2_t=g2.to(device),
        w1_scales_u8=s13,
        w2_scales_u8=s2,
    )
    # A CPU object has no card: its capability matches no table key, so the
    # prefill kernel is taken from 64 tokens on, as on main.
    experts._device_capability = (
        torch.cuda.get_device_capability(device)
        if torch.device(device).type == "cuda"
        else None
    )
    return experts


@pytest.mark.parametrize("path", ["grouped", "dispatch"])
@pytest.mark.parametrize("num_tokens", [1, 6, 40])
def test_both_serving_paths_match_the_reference(device, path, num_tokens):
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
            qc, qs = qpn_prepack(w[e], s[e])
            w[e].view(-1).copy_(qc)
            s[e].view(-1).copy_(qs)
    experts = _skinny_experts(device, w13_d, s13_d, w2_d, s2_d, g1, g2)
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

    The experts go through process_weights_after_loading, so the kernels read
    the layout of a served layer: NVFP4 in the vec4 w13 layout (w13 scale
    mode 3, GLM-5.3-Flash), MXFP4 in E8M0 mode 1 (DeepSeek-V4).
    """
    generator = torch.Generator().manual_seed(4)
    if fmt == "nvfp4":
        w13, s13, w2, s2, g1, g2 = _nvfp4_moe(
            generator, num_experts, hidden_size, intermediate
        )
        ref_s13, ref_s2 = s13, s2
        experts_cls, w13_scale_mode = Nvfp4SkinnySm70Experts, 3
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


def _record_kernel_calls(monkeypatch, *names, run=True):
    """Replace torch.ops._C kernels by recorders; run=True still calls them."""
    calls = []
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
    assert _swiglu_limits(calls) == [(kernel, float, limit)]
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
    assert skinny_w1_splitk(num_tokens, hidden_size) == w1_splitk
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
    assert _swiglu_limits(calls) == [(_W13_SILU, float, limit)]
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
    assert _swiglu_limits(calls) == [(_PREFILL, float, limit)]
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
        "cpu", w13, s13, w2, s2, g, g, gemm1_clamp_limit=gemm1_clamp_limit
    )
    # The vec4 w13 layout a served NVFP4 layer of this shape gets.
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


def test_large_mxfp4_dispatch_matches_reference(device):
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
    ids = torch.randint(experts_count, (tokens, top_k), generator=generator)
    weights = torch.rand(tokens, top_k, generator=generator)
    reference = _reference_moe(
        x, w13, nv_s13, w2, nv_s2, global_scales, global_scales, weights, ids
    )
    w13, s13, w2, s2 = (t.to(device) for t in (w13, s13, w2, s2))
    for e in range(experts_count):
        for w, s in ((w13, s13), (w2, s2)):
            qc, qs = qpn_prepack(w[e], s[e], 32)
            w[e].view(-1).copy_(qc)
            s[e].view(-1).copy_(qs)
    experts = _skinny_experts(device, w13, s13, w2, s2, global_scales, global_scales)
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
        skinny_w1_splitk(tokens, hidden, 2),
        2,
        limit,
    )
    error = (inter_out.float().cpu() - reference).norm() / reference.norm()
    assert error < 2e-3
