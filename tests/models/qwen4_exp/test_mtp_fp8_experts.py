# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config.speculative import SpeculativeConfig
from vllm.models.qwen4_exp.nvidia import mtp_fp8_experts as impl
from vllm.utils.hashing import safe_hash


@pytest.fixture
def should_do_global_cleanup_after_test():
    # These tests only create CPU tensors and never initialize a process group.
    return False


@pytest.mark.parametrize(
    "method,architecture,sampler,valid",
    [
        ("mtp", "Qwen4ExpMTP", "standard", True),
        ("mtp", "Qwen4ExpMTP", "synthetic", False),
        ("mtp", "Qwen3_5MTP", "standard", False),
        ("eagle3", "Qwen4ExpMTP", "standard", False),
    ],
)
def test_fp8_feature_requires_supported_draft_and_real_verification(
    monkeypatch, method, architecture, sampler, valid
):
    monkeypatch.setattr(
        "vllm.platforms.current_platform",
        SimpleNamespace(is_cuda=lambda: True, is_device_capability=lambda cap: True),
    )
    config = SimpleNamespace(
        _drafter_stage_in_profile=lambda: True,
        mtp_expert_quantization="fp8",
        method=method,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture])
        ),
        rejection_sample_method=sampler,
    )
    if valid:
        SpeculativeConfig._verify_mtp_expert_quantization(config)
    else:
        with pytest.raises(ValueError):
            SpeculativeConfig._verify_mtp_expert_quantization(config)


@pytest.mark.parametrize(
    "platform,capability", [("rocm", 90), ("cpu", 0), ("cuda", 80)]
)
def test_fp8_feature_rejects_unsupported_platform(monkeypatch, platform, capability):
    monkeypatch.setattr(
        "vllm.platforms.current_platform",
        SimpleNamespace(
            is_cuda=lambda: platform == "cuda",
            is_device_capability=lambda cap: capability == cap[0] * 10 + cap[1],
        ),
    )
    config = SimpleNamespace(
        _drafter_stage_in_profile=lambda: capability == 70,
        mtp_expert_quantization="fp8",
        method="mtp",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen4ExpMTP"])
        ),
        rejection_sample_method="standard",
    )
    with pytest.raises(ValueError, match="requires CUDA SM70"):
        SpeculativeConfig._verify_mtp_expert_quantization(config)
    # Existing configurations without the opt-in stay available on all platforms.
    config.mtp_expert_quantization = None
    SpeculativeConfig._verify_mtp_expert_quantization(config)


def test_online_fp8_has_a_distinct_compilation_hash():
    config = SimpleNamespace(
        method="mtp",
        mtp_expert_quantization=None,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        use_dflash_family=lambda: False,
        use_dspark=lambda: False,
        use_dflash_ddtree=lambda: False,
    )
    original = SpeculativeConfig.compute_hash(config)
    # Before this fix, both modes used this key. Neither may reuse its artifacts.
    legacy = safe_hash(str([False, False]).encode(), usedforsecurity=False).hexdigest()
    assert original != legacy
    config.mtp_expert_quantization = "fp8"
    fp8 = SpeculativeConfig.compute_hash(config)
    assert fp8 != original
    assert fp8 != legacy
    assert SpeculativeConfig.compute_hash(config) == fp8
    config.mtp_expert_quantization = None
    assert SpeculativeConfig.compute_hash(config) == original


@pytest.mark.parametrize("shape", [(320, 2560), (2560, 160), (16, 16)])
def test_online_rows_keep_shape_and_bound_rounding(shape):
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(shape, generator=generator, dtype=torch.float16)
    weight[0].zero_()
    original = weight.clone()
    quantized, scale = impl.quantize_expert_rows(weight)
    recovered = quantized.float() * scale
    assert quantized.dtype == torch.float8_e4m3fn
    assert quantized.shape == weight.shape
    assert scale.shape == (shape[0], 1)
    assert torch.equal(weight, original)
    assert torch.isfinite(recovered).all()
    assert torch.equal(recovered[0], weight[0].float())
    # E4M3's largest adjacent spacing is 32, so rounding contributes at
    # most half a step at the row scale (plus scale-rounding saturation).
    assert ((recovered - weight.float()).abs() <= 17 * scale).all()
    assert quantized.numel() + scale.numel() * scale.element_size() < weight.numel() * 2


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_checkpoint_rejected(value):
    weight = torch.zeros(8, 8, dtype=torch.float16)
    weight[0, 0] = value
    with pytest.raises(ValueError, match="non-finite"):
        impl.quantize_expert_rows(weight)


def test_padding_preserves_gated_expert_and_still_reduces_storage():
    generator = torch.Generator().manual_seed(9)
    gate_up = torch.randn(320, 64, generator=generator)
    down = torch.randn(64, 160, generator=generator)
    x = torch.randn(3, 64, generator=generator)
    padded_gate_up = impl.pad_expert_matrix(gate_up, True)
    padded_down = impl.pad_expert_matrix(down, False)
    assert padded_gate_up.shape == (512, 64)
    assert padded_down.shape == (64, 256)
    gate, up = (x @ gate_up.T).chunk(2, dim=-1)
    padded_gate, padded_up = (x @ padded_gate_up.T).chunk(2, dim=-1)
    expected = (torch.nn.functional.silu(gate) * up) @ down.T
    actual = (torch.nn.functional.silu(padded_gate) * padded_up) @ padded_down.T
    torch.testing.assert_close(actual, expected)
    # Payload savings survive the required padding: 160/256 * FP16/FP8.
    assert padded_gate_up.numel() + padded_down.numel() < 2 * (
        gate_up.numel() + down.numel()
    )


def test_only_unquantized_draft_experts_are_overridden(monkeypatch):
    unquantized = Mock(spec=impl.UnquantizedFusedMoEMethod)
    fallback = SimpleNamespace(
        packed_modules_mapping={}, get_quant_method=lambda layer, prefix: unquantized
    )
    wrapped = impl.MTPExpertFp8Config(fallback)
    expert = Mock(spec=impl.RoutedExperts)
    fp8 = object()
    monkeypatch.setattr(impl, "MTPFp8SM70MoEMethod", lambda layer: fp8)
    assert wrapped.get_quant_method(expert, "mtp.layers.48.mlp.experts") is fp8
    assert wrapped.get_quant_method(expert, "model.layers.0.mlp.experts") is unquantized
    for prefix in ("mtp.layers.48.mlp.gate", "lm_head", "model.embed_tokens"):
        assert wrapped.get_quant_method(torch.nn.Linear(4, 4), prefix) is unquantized
    assert fallback.get_quant_method(expert, "mtp.layers.48.mlp.experts") is unquantized
    fallback.get_quant_method = lambda layer, prefix: object()
    with pytest.raises(ValueError, match="unquantized checkpoint"):
        wrapped.get_quant_method(expert, "mtp.layers.48.mlp.experts")


def _draft_config(dtype=torch.float16, pp_size=1, expert_parallel=False):
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=dtype),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size, enable_expert_parallel=expert_parallel
        ),
    )


@pytest.mark.parametrize(
    "overrides,supported",
    [
        ({}, True),
        # The drafter is stage-local (built only on the last pipeline rank),
        # so pipeline parallelism must not disable checkpoint FP8 experts.
        ({"pp_size": 2}, True),
        ({"pp_size": 5}, True),
        # Online conversion is only validated on a single stage.
        ({"online": True}, True),
        ({"online": True, "pp_size": 2}, False),
        ({"expert_parallel": True}, False),
        ({"dtype": torch.bfloat16}, False),
        ({"exact_sm70": False}, False),
        ({"quant": "gptq"}, False),
        ({"sampler": "synthetic"}, False),
    ],
)
def test_fp8_experts_support_allows_checkpoint_experts_under_pp(overrides, supported):
    from vllm.models.qwen4_exp.nvidia.mtp import _mtp_fp8_experts_supported

    quant_config = Mock(
        get_name=Mock(return_value=overrides.get("quant", "modelopt_mixed"))
    )
    draft = _draft_config(
        dtype=overrides.get("dtype", torch.float16),
        pp_size=overrides.get("pp_size", 1),
        expert_parallel=overrides.get("expert_parallel", False),
    )
    speculative = SimpleNamespace(
        rejection_sample_method=overrides.get("sampler", "standard")
    )

    assert (
        _mtp_fp8_experts_supported(
            draft,
            quant_config,
            speculative,
            overrides.get("exact_sm70", True),
            overrides.get("online", False),
        )
        is supported
    )
